import json
import os
import sys
from fractions import Fraction
from hashlib import blake2b, sha256
from struct import pack, unpack_from
from subprocess import PIPE, Popen, run
from tempfile import TemporaryFile
from types import SimpleNamespace

import numpy as np
import pytest

from examples.benchmarks import openfhe_post_mlp_42 as control
from examples.benchmarks import openfhe_post_mlp_gain as gain
from examples.benchmarks import openfhe_refresh_roles as roles
from pllm.runtime import host_swap
from pllm.runtime.benchmark_resources import ExecutionResourceScope
from tests.test_ckks_backend import _refresh_observation
from tests.test_openfhe_rms_stage_diagnostic import _receive_handshake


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


def test_higher_gain_clear_parity_headroom_and_resource_quote():
    plans, report = gain.higher_gain_comparison()
    assert report["fixture_sha256"] == gain.FIXTURE_SHA256
    assert report["operand_blake2b256"] == gain.OPERANDS
    assert report["silu_mlp_suffix_sha256"] == gain.SUFFIX_SHA256
    assert report["tower_path"] == [20, 10, 9, 4, 3, 2]
    assert report["rotation_keys"] == (32, 64, 256, 512, 2048)
    assert report["relinearization_keys"] == 1
    assert report["packed_operation_limit"] == 128
    assert (report["rms_live_tower_cap"], report["held_reply_live_tower_cap"]) == (195, 207)
    _, legacy, _, _ = control.fixture()
    original, original_end = gain._records(legacy, 0, 114)
    _, suffix_offset = gain._records(legacy, original_end, 114)
    _, pre = gain.comparison()
    pre_bytes = pre["arms"]["pre"]["rms_schedules"][0]["plan_bytes"] * 2 + len(legacy[suffix_offset:])
    for boost, added, count, digest, peak in (
        (32, 5, 119, "d2b2a7d768aff84ce3dfec2ed036f36fb119da527051a13d39a78a0f3d1b3524", 5_293_126_550),
        (64, 6, 120, "bd5a8c52ec3e4b250dc003378b24169ed0c54caeff6dd43f494628f5eabce4cc", 5_293_126_610),
    ):
        plan, row = plans[boost], report["arms"][boost]
        records, end = gain._records(plan, 0, count)
        phase_two, end = gain._records(plan, end, count)
        assert phase_two == records
        assert plan[end:] == legacy[suffix_offset:]
        assert row["full_plan_sha256"] == sha256(plan).hexdigest()
        assert row["full_plan_blake2b256"] == blake2b(plan, digest_size=32).hexdigest() == digest
        assert row["inserted_self_adds"] == added
        assert row["prefix_operations"] == 21 + added
        assert records[:5] == original[:5]
        assert [unpack_from("<HHH", record) for record in records[5:5 + added]] == [
            (0, step, step) for step in range(5, 5 + added)
        ]
        # Every old opcode is preserved. The affine coefficient absorbs the
        # reciprocal; epsilon, gamma and the original scaled skip stay fixed.
        for index, (before, after) in enumerate(zip(original, records[:5] + records[5 + added:], strict=True), 1):
            op, left, rhs = unpack_from("<HHH", before)
            assert unpack_from("<HHH", after) == (
                op, left + (added if left >= 5 else 0), rhs + (added if op in (0, 1) and rhs >= 5 else 0),
            )
            if index == 22:
                np.testing.assert_array_equal(
                    np.frombuffer(after, dtype="<f8", offset=6) * boost, np.frombuffer(before, dtype="<f8", offset=6),
                )
            else:
                assert after[6:] == before[6:]
        assert row["checked_terminal_slots"] == 16_384 and row["numeric_pass"]
        assert np.max(row["rms_relative_l2_per_row"]) < 2e-8
        assert max(row["mlp_max_abs_error_per_phase"]) < 7e-8
        assert row["max_abs_error_padding_by_phase_and_terminal"] == [[0, 0], [0, 0]]
        for schedule, headroom in zip(row["rms_schedules"], row["ideal_headroom_per_phase"], strict=True):
            assert (schedule["operations"], schedule["live_towers"]) == (count, 193)
            assert schedule["plan_bytes"] == 983_838 + 6 * added
            assert headroom["pre_rescale_square"]["conservative_slot_bound"] == 1
            assert headroom["gained_reduction"]["conservative_slot_bound"] == 128 * boost
            assert headroom["pre_rescale_affine"]["conservative_slot_bound"] == pytest.approx(256 / 19)
            for stage in headroom.values():
                assert 0 < stage["actual_slot_max_abs"] < stage["conservative_slot_bound"]
                assert stage["conservative_coefficient_margin_bits"] > 588
        quote = row["resource_quote"]
        assert quote["plan_bytes"] == len(plan) == 2_655_970 + 12 * added
        assert len(plan) - pre_bytes == 12 * (added - 4)
        assert quote["estimated_peak_bytes"] == peak
        assert quote["peak_evaluation_live_towers_including_held_results"] == 205
        assert quote["ciphertext_upload_bytes"] == (160 << 20) + 32
        assert quote["ciphertext_download_bytes"] == (48 << 20) + 32
    assert report["arms"][32]["rms_relative_l2_per_row"] == report["arms"][64]["rms_relative_l2_per_row"]
    assert report["arms"][32]["mlp_max_abs_error_per_phase"] == report["arms"][64]["mlp_max_abs_error_per_phase"]


@pytest.mark.parametrize("boost", [0, 2, 31, 65, 128, 32.0, True])
def test_composed_gain_refuses_out_of_profile_gain(boost):
    with pytest.raises(ValueError, match="unsupported composed reduction gain"):
        gain._build([], gain.SQUARE_RECORD, boost)


def test_higher_gain_refuses_post_rotation_and_live_selection():
    with pytest.raises(ValueError, match="invalid composed reduction gain insertion"):
        gain._build([], 21, 32)
    with pytest.raises(ValueError, match="invalid generated composed gain arm"):
        gain.live("unused", "pre32")


def test_higher_gain_refuses_ideal_slot_bound_violation():
    source = np.zeros(control.SLOTS)
    _, plan, _, _ = control.fixture()
    records, _ = gain._records(plan, 0, 114)
    encoded, *_ = gain._build(records, gain.SQUARE_RECORD, 32)
    records, _ = gain._records(encoded, 0, 119)
    values = gain.replay(SimpleNamespace(records=records), source)
    values[10][0] = 4097
    with pytest.raises(ValueError, match="gained_reduction ideal slot headroom exhausted"):
        gain._prefix_headroom(source, records, values, 32)


def test_higher_gain_refuses_unpinned_plan(monkeypatch):
    prefix, rms, plan = gain.HIGHER_GAIN_PINS[32]
    monkeypatch.setitem(gain.HIGHER_GAIN_PINS, 32, (prefix, rms, "0" + plan[1:]))
    with pytest.raises(ValueError, match="32x full plan digest drift"):
        gain.higher_gain_comparison()


@pytest.mark.parametrize("reduction_gain", [16, 64])
def test_mixed_generated_packed_replay_checks_all_rows_and_slots(reduction_gain):
    report = gain.mixed_comparison(reduction_gain)
    doublings = reduction_gain.bit_length() - 1
    assert report["fixture_sha256"] != gain.FIXTURE_SHA256
    assert report["full_plan_sha256"] != gain.ARMS["pre"][3]
    assert report["silu_mlp_suffix_sha256"] == gain.SUFFIX_SHA256
    assert (report["reduction_gain"], report["inverse_rms_degree"]) == (reduction_gain, 35)
    assert report["tower_path"] == [20, 10, 9, 4, 3, 2]
    assert report["rotation_keys"] == (32, 64, 256, 512, 2048)
    assert report["relinearization_keys"] == 1
    assert report["checked_terminal_slots"] == 24_576
    assert report["rms_live_tower_cap"] == 195
    assert report["held_reply_live_towers"] == 24
    assert report["peak_live_towers_with_held_replies"] == 217
    assert report["held_reply_live_tower_cap"] == 207
    assert report["held_reply_live_tower_excess"] == 10

    observed_energies = []
    for phase, rows, prefix, features in zip(
        report["phases"], gain._mixed_rows(), (4, 5, 6), ([128, 32, 128, 32], [32], [128]), strict=True,
    ):
        count = len(features)
        assert (phase["active_rows"], phase["prefix_length"]) == (count, prefix)
        assert phase["nonzero_features_per_row"] == features
        assert phase["checked_terminal_slots"] == 8192
        assert phase["residual_max_abs"] <= 1 / 16
        assert phase["max_abs_inactive_by_terminal"] == [0, 0]
        assert phase["max_abs_error_inactive_by_terminal"] == [0, 0]
        assert len(phase["rms_relative_l2_per_row"]) == count
        assert max(phase["rms_relative_l2_per_row"]) < 2e-8
        assert max(phase["packed_gate_max_abs_per_row"]) < control.GATE_RANGE
        assert max(phase["gate_max_abs_error_per_row"]) < 4e-8
        assert phase["max_abs_error_active_by_terminal"][1] == phase["mlp_max_abs_error_all_slots"]
        assert phase["mlp_max_abs_error_all_slots"] < 1.5e-7
        assert phase["reduction_prefix_operations"] == 21 + doublings
        assert (phase["rms_schedule"]["operations"], phase["rms_schedule"]["live_towers"]) == (114 + doublings, 193)
        packed = control._pack(rows).reshape(control.WIDTH, control.STRIDE)
        np.testing.assert_array_equal(packed[:, :count], rows.T)
        assert not packed[:, count:].any()
        low, high = control.REPEATED_CONTROL
        for row, exact, (lower, upper) in zip(
            rows, phase["scaled_energy_exact_per_row"], phase["scaled_energy_outward_bounds_per_row"], strict=True,
        ):
            scale = control.TRAINED_POST_RMS
            energy = (sum(Fraction(float(x))**2 for x in row) / control.WIDTH + Fraction(scale.epsilon)) * scale.gain**2
            assert low <= lower <= energy == Fraction(exact) <= upper <= high
            nonzero = row[row != 0]
            assert np.unique(np.abs(nonzero)).size == 1 and nonzero.min() < 0 < nonzero.max()
            observed_energies.append(energy)
    near = low * (1 + 16 * np.finfo(np.float64).eps)
    np.testing.assert_array_max_ulp(
        [float(energy) for energy in observed_energies],
        [near, near, low + 2**-20, low + 2**-20, near, near], maxulp=1,
    )
    assert observed_energies[0] == observed_energies[1] == observed_energies[4] == observed_energies[5]
    assert observed_energies[2] == observed_energies[3]
    prefill, sparse, dense = gain._mixed_rows()
    assert np.abs(prefill[1]).max() == 2 * np.abs(prefill[0]).max()
    assert np.abs(prefill[3]).max() == 2 * np.abs(prefill[2]).max()
    assert np.abs(sparse).max() == 2 * np.abs(dense).max()


@pytest.mark.parametrize("widen_first_decode", [False, True], ids=["4-1-1", "decode-uses-four-lanes"])
@pytest.mark.parametrize("reduction_gain", [16, 64])
def test_mixed_packed_mlp_masks_match_serialized_diagonals(monkeypatch, widen_first_decode, reduction_gain):
    baseline = gain.mixed_comparison(reduction_gain)
    _, plan, _, _ = control.fixture()
    _, offset = gain._records(plan, 0, 114)
    _, offset = gain._records(plan, offset, 114)
    suffix = plan[offset:]
    assert sha256(suffix).hexdigest() == gain.SUFFIX_SHA256
    _, offset = gain._records(suffix, 0, 26)
    gate, up, down = np.frombuffer(suffix, dtype="<f8", offset=offset).reshape(3, control.WIDTH, control.WIDTH)

    projections = (("gate", gate), ("up", up), ("down", down))
    calls = iter(
        (phase, lanes, group)
        for phase, lanes in enumerate((4, 1, 1))
        for group in (projections[:2], projections[2:])
    )
    dense_tiles = gain._dense_tiles
    checked = {}
    mismatches = {}

    def inspect_tiles(arithmetic, source, diagonals, active_rows, stride, babies):
        phase, lanes, group = next(calls)
        assert (stride, babies) == (control.STRIDE, 8)
        # BSGS visits giant blocks in reverse, but baby steps in forward order.
        ordered = [
            (name, weights)
            for name, tile in group
            for weights in tile.reshape(-1, 8, control.WIDTH)[::-1].reshape(-1, control.WIDTH)
            if weights.any()
        ]
        expected = iter(ordered)
        lane_mask = np.arange(stride) < lanes
        multiply_plain = arithmetic.multiply_plain

        def inspect_mask(value, coefficients):
            name, weights = next(expected)
            key = phase, name
            checked[key] = checked.get(key, 0) + 1
            mask = np.asarray(coefficients).reshape(control.WIDTH, stride)
            if not np.array_equal(mask, np.where(lane_mask, weights[:, None], 0.0)):
                mismatches[key] = mismatches.get(key, 0) + 1
            return multiply_plain(value, coefficients)

        if widen_first_decode and phase == 1:
            active_rows = 4
        with monkeypatch.context() as patch:
            patch.setattr(arithmetic, "multiply_plain", inspect_mask)
            yield from dense_tiles(arithmetic, source, diagonals, active_rows, stride, babies)
        assert next(expected, None) is None, "missing dense multiply_plain call"

    monkeypatch.setattr(gain, "_dense_tiles", inspect_tiles)
    observed = gain.mixed_comparison(reduction_gain)
    assert next(calls, None) is None
    assert checked == {
        (phase, name): np.count_nonzero(tile.any(axis=1))
        for phase in range(3) for name, tile in projections
    }
    assert all(checked.values())
    assert observed == baseline
    assert observed["phases"][1]["max_abs_inactive_by_terminal"] == [0, 0]
    if widen_first_decode:
        assert mismatches == {key: count for key, count in checked.items() if key[0] == 1}
    else:
        assert not mismatches, f"serialized dense masks differ by phase and projection: {mismatches}"


@pytest.mark.parametrize(("fault", "message"), [
    ("order", "mixed fixture digest drift"),
    ("shape", "invalid generated post-MLP rows"),
    ("nonfinite", "invalid generated post-MLP rows"),
    ("energy", "paired energies differ"),
    ("ceiling", "exceeds the 1/16 ceiling"),
])
def test_mixed_generated_refuses_input_contradictions(monkeypatch, fault, message):
    prefill, sparse, dense = gain._mixed_rows()
    if fault == "order":
        sparse, dense = dense, sparse
    elif fault == "shape":
        dense = dense[:, :-1]
    elif fault == "nonfinite":
        dense[0, 0] = np.inf
    elif fault == "energy":
        dense[0, 0] = np.nextafter(dense[0, 0], np.inf)
    else:
        dense[0, 0] = np.nextafter(1 / 16, np.inf)
    monkeypatch.setattr(gain, "_mixed_rows", lambda: (prefill, sparse, dense))
    with pytest.raises(ValueError, match=message):
        gain.mixed_comparison()


@pytest.mark.parametrize(("terminal", "slot", "value", "message"), [
    (0, 1, 2**-42, "clear_padding"),
    (1, 3, 2**-42, "clear_padding"),
    (1, 0, np.nan, "nonfinite"),
    (0, 0, 1e-4, "rms_row_relative"),
    (1, 0, 1e-4, "mlp_all"),
])
def test_mixed_generated_refuses_decode_terminal_contradictions(monkeypatch, terminal, slot, value, message):
    validate = gain._mixed_terminal_report

    def corrupt_decode(actual, expected, phase, *, mode):
        if phase is gain._MixedPhase.FIRST_DECODE:
            actual[terminal, slot] += value
        return validate(actual, expected, phase, mode=mode)

    monkeypatch.setattr(gain, "_mixed_terminal_report", corrupt_decode)
    with pytest.raises(gain._MixedTerminalRefused, match=f"^mixed_terminal_refused clear 1 5 1 {message}$"):
        gain.mixed_comparison()


def test_mixed_terminal_exact_allowlist():
    suffixes = "shape nonfinite reference_padding rms_row_relative rms_padding mlp_padding mlp_all".split()
    expected = {
        f"mixed_terminal_refused {mode} {phase} {suffix}".encode()
        for mode in ("clear", "encrypted") for phase in ("0 4 4", "1 5 1", "2 6 1")
        for suffix in suffixes + (["clear_padding"] if mode == "clear" else [])
    }
    assert gain.MIXED_REFUSAL_ALLOWLIST == expected
    for line in expected:
        assert b" " + line not in expected and line + b"\n" not in expected and line + b" 1e-4" not in expected


@pytest.mark.parametrize("mode", list(gain._MixedMode))
@pytest.mark.parametrize("phase", list(gain._MixedPhase))
def test_mixed_terminal_first_criterion_and_phase(mode, phase):
    index, prefix, rows = phase.value
    expected = np.zeros((2, control.SLOTS))
    expected[0, :rows] = 1
    actual = expected.copy()
    actual[0, 0] = actual[0, rows] = actual[1, rows] = actual[1, 0] = 2
    expected[1, rows] = 2
    actual[1, -1] = np.nan

    def refuses(criterion, value=actual):
        with pytest.raises(gain._MixedTerminalRefused) as refusal:
            gain._mixed_terminal_report(value, expected, phase, mode=mode)
        assert str(refusal.value) == f"mixed_terminal_refused {mode.value} {index} {prefix} {rows} {criterion}"

    refuses("shape", actual[:, :-1])
    refuses("nonfinite")
    actual[1, -1] = 0
    refuses("reference_padding")
    expected[1, rows] = 0
    if mode is gain._MixedMode.CLEAR:
        refuses("clear_padding")
        actual[:, rows] = 0
    refuses("rms_row_relative")
    actual[0, 0] = 1
    if mode is gain._MixedMode.ENCRYPTED:
        refuses("rms_padding")
        actual[0, rows] = 0
        refuses("mlp_padding")
        actual[1, rows] = 0
    refuses("mlp_all")
    actual[1, 0] = 0
    assert gain._mixed_terminal_report(actual, expected, phase, mode=mode)["checked_terminal_slots"] == 8192
    expected[0, 0] = actual[0, 0] = 0
    refuses("rms_row_relative")  # Zero reference norm is a refusal without a NumPy warning.


def test_mixed_generated_refuses_packed_plan_drift(monkeypatch):
    build = gain._build

    def flip_inactive_gamma_sign(records, insert, boost):
        encoded, *quotes = build(records, insert, boost)
        # Signed zero is numerically equivalent, but different packed plan bytes.
        assert encoded[-1] == 0
        return encoded[:-1] + b"\x80", *quotes

    monkeypatch.setattr(gain, "_build", flip_inactive_gamma_sign)
    with pytest.raises(ValueError, match="mixed full plan digest drift"):
        gain.mixed_comparison()


def test_mixed_generated_decode_refuses_prefill_mask():
    _, legacy, _, _ = control.fixture()
    records, _ = gain._records(legacy, 0, 114)
    prefill, *_ = gain._build(records, gain.ARMS["pre"][0], 16)
    records, _ = gain._records(prefill, 0, 118)
    decode = control._pack(gain._mixed_rows()[1])
    with pytest.raises(ValueError, match="affine coefficient or epsilon offset drift"):
        gain._replay_rms(decode, records, 16, active_rows=1)


def test_mixed_pre64_pins_and_preserves_fixture_oracle_and_suffix():
    data16, plan16, expected16, _, clear16 = gain._mixed_live_fixture()
    data, plan, expected, schedule, clear = gain._mixed_live_fixture(64)
    assert data == data16
    np.testing.assert_array_equal(expected, expected16)
    assert blake2b(plan16, digest_size=32).hexdigest() == (
        "037e7e516afc49652b5086494c5cb508bf15b6848cb5e73d129367b83d488421"
    )
    assert len(plan) == 3_639_916
    assert sha256(plan).hexdigest() == "beab5f31a0640a120f2379e240d43338809fcf6afdbdd69fa211a441aa79ac50"
    assert blake2b(plan, digest_size=32).hexdigest() == (
        "b155f8120087d43be20867001e429866933d85a6482286f0c1a6636b74847e7d"
    )
    offset16 = offset = 0
    for phase in range(3):
        previous = offset
        _, offset = gain._records(plan, offset, 120)
        _, offset16 = gain._records(plan16, offset16, 118)
        if phase:
            assert sha256(plan[previous:offset]).hexdigest() == (
                "9c06fc44815520120622fa2b7c62da25d376ce427f57540b589d8dec49adc500"
            )
        assert clear["phases"][phase]["scaled_energy_exact_per_row"] == (
            clear16["phases"][phase]["scaled_energy_exact_per_row"]
        )
    assert plan[offset:] == plan16[offset16:]
    quote = gain._resource_quote(data, plan, schedule, expected, private_reply=True)
    assert quote["evaluation_live_towers_per_phase"] == [193, 193, 193]
    assert quote["prior_reply_ciphertext_towers"] == 0
    assert (clear["rms_live_tower_cap"], clear["held_reply_live_tower_cap"]) == (195, 207)
    assert (quote["payload_allowance_bytes"], quote["estimated_peak_bytes"], quote["launch_available_bytes"]) == (
        16_951_728, 5_362_394_200, 9_219_061_234,
    )


@pytest.mark.parametrize(("arm_args", "reduction_gain"), [([], 16), (["--arm", "mixed-pre64"], 64)])
def test_mixed_clear_cli_selects_gain(monkeypatch, capsys, arm_args, reduction_gain):
    monkeypatch.setattr(sys, "argv", ["gain", "--mixed-clear", *arm_args])
    gain.main()
    out, err = capsys.readouterr()
    report = json.loads(out)
    assert not err
    assert (report["reduction_gain"], report["checked_terminal_slots"]) == (reduction_gain, 24_576)


@pytest.mark.parametrize("fault", ["phase", "affine", "epsilon"])
def test_mixed_pre64_rejects_substituted_phase_and_coefficients(monkeypatch, fault):
    build = gain._build
    _, plan, _, _, _ = gain._mixed_live_fixture(64)
    _, offset = gain._records(plan, 0, 120)
    prefill = plan[:offset]

    def substitute(records, insert_after, reduction_gain):
        encoded, prefix, peaks, quote, kept = build(records, insert_after, reduction_gain)
        if sha256(encoded).hexdigest() == gain._MIXED_PRE64_DECODE_SHA256:
            if fault == "phase":
                encoded = prefill
            else:
                parsed, _ = gain._records(encoded, 0, 120)
                affine = gain.AFFINE_RECORD - 1 + 6
                index = affine + (fault == "epsilon")
                encoded = _flip_byte(encoded, 2 + sum(map(len, parsed[:index])) + 6)
        return encoded, prefix, peaks, quote, kept

    monkeypatch.setattr(gain, "_build", substitute)
    with pytest.raises(ValueError, match="mixed phase RMS digest drift"):
        gain.mixed_comparison(64)


@pytest.mark.parametrize("arm,reduction_gain", [("mixed-pre", 16), ("mixed-pre64", 64)])
@pytest.mark.parametrize("fault", [
    None, "late-child", "short-decode", "padding", "retirement", "final-sample", "padding-and-final-sample",
])
def test_mixed_private_reply_publication(monkeypatch, tmp_path, capsys, fault, arm, reduction_gain):
    data, plan, expected, schedule, clear = gain._mixed_live_fixture(reduction_gain)
    assert len(data) == 98_304 and len(plan) == (3_639_916 if reduction_gain == 64 else 3_639_880)
    assert blake2b(data, digest_size=32).hexdigest() == (
        "36bf3ccbe0c73238d9cadf7e69816306dd8904bc669614a910df7fcfdfadd350"
    )

    def select_fixture(selected_gain):
        assert selected_gain == reduction_gain
        return data, plan, expected, schedule, clear

    monkeypatch.setattr(gain, "_mixed_live_fixture", select_fixture)
    monkeypatch.setattr(host_swap, "host_snapshot", lambda: _refresh_observation(26))
    monkeypatch.setattr(gain.os, "fstatvfs", lambda _: SimpleNamespace(f_frsize=4096, f_bavail=1 << 20))
    probe = tmp_path / "probe"
    probe.touch()
    monkeypatch.setattr(sys, "argv", ["gain", "--openfhe-probe", str(probe), "--arm", arm])
    scratch = []
    actual = expected.copy()
    # The native oracle tolerates CKKS noise in unused rows.
    actual[1, 0, 1] = 1e-4 if fault in ("padding", "padding-and-final-sample") else 2**-42

    def run_roles(binary, fixture, **options):
        assert binary == probe and fixture == data and options["packed_plan"] == plan
        assert options["composed_gain_42"] == arm and options["continuation_evaluator_threads"] == 1
        scratch.append(options["rms_scratch_fd"])
        if fault == "late-child":
            raise RuntimeError("late child exit failure")
        output = actual.tobytes()
        return output[:-8] if fault == "short-decode" else output

    def fail(*args, **kwargs):
        raise RuntimeError(fault)

    monkeypatch.setattr(control, "run_roles", run_roles)
    if fault == "retirement":
        monkeypatch.setattr(ExecutionResourceScope, "_retire", fail)
    elif fault in ("final-sample", "padding-and-final-sample"):
        monkeypatch.setattr(ExecutionResourceScope, "finish", fail)
    if fault == "padding":
        def finish_and_check(scope):
            with pytest.raises(OSError):
                os.fstat(scratch[0])
            assert scope._scopefull.records["retire"].action_ack
            finish(scope)
            assert scope.final_ack == scope.final_request > 0

        finish = ExecutionResourceScope.finish
        monkeypatch.setattr(ExecutionResourceScope, "finish", finish_and_check)
        with pytest.raises(SystemExit, match="^mixed_terminal_refused encrypted 1 5 1 rms_padding$"):
            gain.main()
        assert capsys.readouterr() == ("", "")
    elif fault:
        with pytest.raises((RuntimeError, ValueError), match={
            "late-child": "late child", "short-decode": "reply length",
            "retirement": "retirement", "final-sample": "final-sample", "padding-and-final-sample": "final-sample",
        }[fault]):
            gain.main()
        assert capsys.readouterr().out == ""
    else:
        gain.main()
        report = json.loads(capsys.readouterr().out)
        assert report["numeric_pass"] and report["checked_terminal_slots"] == 24_576
        assert [len(p["rms_relative_l2_per_row"]) for p in report["terminal_phases"]] == [4, 1, 1]
        quote = report["resource_quote"]
        assert quote["evaluation_live_towers_per_phase"] == [193, 193, 193]
        assert quote["prior_reply_ciphertext_towers"] == 0
        assert quote["serialized_pair_towers"] == 12
        assert quote["prior_reply_spool_bytes"] == (48 << 20) + 32
        assert quote["final_reply_spool_bytes"] == quote["client_raw_reply_allowance_bytes"] == (72 << 20) + 48
        assert quote["key_spool_bytes"] == (6 * 296) << 20
        assert quote["key_spool_records"] == 6
        assert quote["estimated_peak_bytes"] == (5_362_394_200 if reduction_gain == 64 else 5_362_394_020)
        assert quote["minimum_scratch_disk_bytes"] == 3 << 30
        assert quote["reply_commit_bytes"] == 55
    assert len(scratch) == 1
    with pytest.raises(OSError):
        os.fstat(scratch[0])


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

    def shifted_insert(records, insert, boost):
        return build(records, 21 if insert == 5 else insert, boost)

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


@pytest.mark.parametrize("fault", [None, "numeric", "nonfinite", "role", "retirement"])
@pytest.mark.parametrize("arm", ["pre", "pre64"])
def test_composed_gain_retains_finite_numeric_failures_only_after_role_success(monkeypatch, fault, arm):
    data, legacy, expected, _ = control.fixture()
    monkeypatch.setattr(host_swap, "host_snapshot", lambda: _refresh_observation(26))
    monkeypatch.setattr(gain.os, "fstatvfs", lambda _: SimpleNamespace(f_frsize=4096, f_bavail=1 << 20))
    actual = expected.copy()
    if fault in ("numeric", "retirement"):
        actual[0, 0, 0] += 1e-4
        actual[0, 0, 4] += 1e-4
        actual[1, 1, 4] += 1e-4
    elif fault == "nonfinite":
        actual[1, 1, 0] = np.nan
    descriptors = []

    def run_roles(probe, fixture, **options):
        assert probe == "probe" and fixture == data
        assert options["resources"] is not None and options["continuation_evaluator_threads"] == 1
        assert options["composed_gain_42"] == arm
        plan = options["packed_plan"]
        assert len(plan) == len(legacy) + (72 if arm == "pre64" else 48)
        if arm == "pre64":
            assert sha256(plan).hexdigest() == "a92a3b3adca41834fba44df5ad4d20fe7ba02f1964309b35b8d1d122a6fd0faa"
            assert blake2b(plan, digest_size=32).hexdigest() == (
                "bd5a8c52ec3e4b250dc003378b24169ed0c54caeff6dd43f494628f5eabce4cc"
            )
        descriptors.append(options["rms_scratch_fd"])
        if fault == "role":
            raise RuntimeError("injected role failure")
        return actual.astype("<f8").tobytes()

    monkeypatch.setattr(control, "run_roles", run_roles)
    if fault == "retirement":
        def retire(scope, *, _check):
            raise RuntimeError("injected retirement failure")

        monkeypatch.setattr(ExecutionResourceScope, "_retire", retire)
    if fault in ("role", "nonfinite", "retirement"):
        with pytest.raises((RuntimeError, ValueError), match="injected role|nonfinite|injected retirement"):
            gain.live("probe", arm)
    else:
        report = json.loads(gain.live("probe", arm))
        assert report["numeric_pass"] == (fault is None)
        assert report["checked_terminal_slots"] == 16384
        assert report["threshold_failures"]["rms_relative_l2_rows"][0] == [fault == "numeric", False, False, False]
        assert report["threshold_failures"]["rms_padding_phases"] == [fault == "numeric", False]
        assert report["threshold_failures"]["mlp_phases"] == [False, fault == "numeric"]
        quote = report["resource_quote"]
        assert quote["plan_bytes"] == (2_656_042 if arm == "pre64" else 2_656_018)
        assert quote["fixture_bytes"] == 65536
        assert quote["estimated_peak_bytes"] == (5_293_126_610 if arm == "pre64" else 5_293_126_490)
        if arm == "pre64":
            clear = report["clear_comparison"]
            assert clear["reduction_gain"] == 64 and clear["prefix_operations"] == 27
            assert clear["resource_quote"] == quote
            assert quote["payload_allowance_bytes"] == 12_917_928
            assert quote["peak_evaluation_live_towers_including_held_results"] == 205
            assert [(row["operations"], row["plan_bytes"], row["live_towers"]) for row in report["schedule"]["rms"]] == [
                (120, 983_874, 193), (120, 983_874, 193),
            ]
        assert quote["minimum_scratch_disk_bytes"] == 3 << 30
        assert quote["ciphertext_upload_bytes"] == (160 << 20) + 32
        assert quote["ciphertext_download_bytes"] == (48 << 20) + 32
    assert len(descriptors) == 1
    with pytest.raises(OSError):
        os.fstat(descriptors[0])


@pytest.mark.parametrize("arm", ["pre64", "pre32", "unknown"])
def test_composed_gain_cli_selects_only_bound_arms(monkeypatch, capsys, tmp_path, arm):
    probe = tmp_path / "probe"
    probe.touch()
    monkeypatch.setattr(sys, "argv", ["gain", "--openfhe-probe", str(probe), "--arm", arm])

    def live(binary, selection):
        assert binary == probe and selection == "pre64"
        return "bound"

    monkeypatch.setattr(gain, "live", live)
    if arm == "pre64":
        gain.main()
        assert capsys.readouterr().out == "bound"
    else:
        with pytest.raises(SystemExit, match="2"):
            gain.main()
        assert "invalid choice" in capsys.readouterr().err


@pytest.mark.parametrize("arm", ["pre32", "unknown"])
def test_role_driver_refuses_unbound_composed_gain_selectors(monkeypatch, arm):
    monkeypatch.setattr(roles, "sys", SimpleNamespace(platform="darwin"))
    with pytest.raises(ValueError, match="post-MLP 42 requires its own"):
        roles.run_roles("probe", b"fixture", packed_plan=b"plan", resources=object(),
                        composed_gain_42=arm, continuation_evaluator_threads=1, rms_scratch_fd=3)


@pytest.mark.parametrize("conflict", ["post_mlp_42", "identity_floor_42", "rms_stage_42", "unary", "scratch"])
def test_role_driver_refuses_composed_gain_geometry_conflicts(monkeypatch, conflict):
    monkeypatch.setattr(roles.sys, "platform", "darwin")
    options = {"packed_plan": b"test", "resources": object(), "composed_gain_42": "pre",
               "continuation_evaluator_threads": 1, "rms_scratch_fd": 3}
    if conflict == "scratch":
        options.pop("rms_scratch_fd")
    else:
        options[conflict] = ("eval", 0, 5) if conflict == "rms_stage_42" else True
    with pytest.raises(ValueError, match="isolated Darwin|Darwin resource-supervised"):
        roles.run_roles("probe", b"test", **options)


@pytest.fixture(scope="module")
def composed_generated():
    return control.fixture()[0], {**gain.comparison()[0], "pre64": gain.higher_gain_comparison()[0][64]}


@pytest.fixture
def composed_native_probe():
    probe = os.environ.get("PLLM_OPENFHE_COMPOSED_GAIN_PROBE")
    if not probe or sys.platform != "darwin":
        pytest.skip("requires the frozen generated composed-gain probe on Darwin")
    return probe


@pytest.mark.parametrize("fault", ["short", "trailing", "reordered", "substituted"])
def test_composed_native_refuses_wrong_fixture_before_peer_io(composed_native_probe, composed_generated, fault):
    data, _ = composed_generated
    phase_bytes = len(data) // 2
    altered, message = {
        "short": (data[:phase_bytes], b"short residual fixture"),
        "trailing": (data + b"\x00", b"trailing residual fixture bytes"),
        "reordered": (data[phase_bytes:] + data[:phase_bytes], b"ordered generated composed gain fixture"),
        "substituted": (_flip_byte(data, 0), b"ordered generated composed gain fixture"),
    }[fault]
    result = run(
        [composed_native_probe, "refresh-client-v1", "2147483646", "2147483647", "--packed-inputs",
         "--post-mlp-gain-42=pre"],
        input=altered, capture_output=True, timeout=10,
    )
    assert result.returncode != 0 and not result.stdout and message in result.stderr


@pytest.mark.parametrize("fault", ["short", "trailing", "cross-arm", "legacy-plan", "reordered", "legacy-geometry"])
def test_composed_native_refuses_wrong_plan_before_admission(composed_native_probe, composed_generated, tmp_path, fault):
    _, plans = composed_generated
    plan = plans["pre"]
    _, phase_end = gain._records(plan, 0, 118)
    _, rms_end = gain._records(plan, phase_end, 118)
    # The two RMS sections are identical. Moving one past the suffix is a
    # distinguishable record reorder; swapping residual phases is tested separately.
    reordered = plan[:phase_end] + plan[rms_end:] + plan[phase_end:rms_end]
    scratch = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with TemporaryFile() as file:
            file.write({"short": plan[:64], "trailing": plan + b"\0", "cross-arm": plans["post"],
                        "legacy-plan": plans["baseline"], "reordered": reordered,
                        "legacy-geometry": plan}[fault])
            file.seek(0)
            command = [composed_native_probe, "refresh-evaluator-v1", str(file.fileno())]
            if fault == "legacy-geometry":
                command += ["--packed-inputs", "--post-mlp-42", "--evaluator-threads=1"]
                message = b"post-MLP packed operation count differs"
            else:
                command += [str(scratch), "--packed-inputs", "--post-mlp-gain-42=pre", "--evaluator-threads=1"]
                message = b"plan does not match the generated composed gain arm"
            result = run(command, input=b"", pass_fds=(file.fileno(), scratch), capture_output=True, timeout=30)
        assert result.returncode != 0 and not result.stdout and message in result.stderr
    finally:
        os.close(scratch)


@pytest.mark.parametrize("arm", ["pre32", "unknown"])
def test_composed_native_refuses_unbound_selector(composed_native_probe, arm):
    result = run(
        [composed_native_probe, "refresh-evaluator-v1", "--packed-inputs",
         f"--post-mlp-gain-42={arm}", "--evaluator-threads=1"],
        input=b"", capture_output=True, timeout=10,
    )
    assert result.returncode != 0 and not result.stdout and b"invalid generated composed gain arm" in result.stderr


@pytest.mark.parametrize("fault", ["cross-arm", "changed-gain"])
@pytest.mark.parametrize("arm", ["pre64", "mixed-pre64"])
def test_composed_native_pre64_rejects_unbound_plan(composed_native_probe, composed_generated, tmp_path, fault, arm):
    if arm == "mixed-pre64":
        other_plan = gain._mixed_live_fixture()[1]
        pinned_plan = gain._mixed_live_fixture(64)[1]
    else:
        _, plans = composed_generated
        other_plan, pinned_plan = plans["pre"], plans["pre64"]
    plan = pinned_plan
    if fault == "cross-arm":
        plan = other_plan
    else:
        # Keep the exact byte length and graph; change the first affine coefficient from /64 to /32.
        records, _ = gain._records(plan, 0, 120)
        affine = gain.AFFINE_RECORD - 1 + 6
        offset = 2 + sum(map(len, records[:affine])) + 6
        coefficient, = unpack_from("<d", plan, offset)
        assert coefficient != 0
        plan = plan[:offset] + pack("<d", 2 * coefficient) + plan[offset + 8:]
        assert len(plan) == len(pinned_plan)
    scratch = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with TemporaryFile() as stream:
            stream.write(plan)
            stream.seek(0)
            result = run(
                [composed_native_probe, "refresh-evaluator-v1", str(stream.fileno()), str(scratch),
                 "--packed-inputs", f"--post-mlp-gain-42={arm}", "--evaluator-threads=1"],
                input=b"", pass_fds=(stream.fileno(), scratch), capture_output=True, timeout=30,
            )
        assert result.returncode != 0 and not result.stdout
        assert b"plan does not match the generated composed gain arm" in result.stderr
    finally:
        os.close(scratch)


def _composed_admission(data, plan, arm="pre"):
    arm_id = {"pre": b"\1", "pre64": b"\3"}[arm]
    return arm_id + b"".join(blake2b(value, digest_size=32).hexdigest().encode() for value in (data, plan)) + bytes(32)


def _composed_confirmation(admission, tag):
    return b"\x7a" + blake2b(b"pllm-openfhe-composed-gain-epoch-v1:" + admission + tag,
                             digest_size=32).hexdigest().encode()


@pytest.mark.parametrize("fault", ["legacy-marker", "cross-arm", "fixture", "plan", "epoch"])
@pytest.mark.parametrize("arm", ["pre", "pre64"])
def test_composed_native_client_withholds_material_on_binding_fault(
    composed_native_probe, composed_generated, fault, arm,
):
    data, plans = composed_generated
    admission = _composed_admission(data, plans["post" if fault == "plan" else arm], arm)
    if fault == "cross-arm":
        admission = b"\2" + admission[1:]
    elif fault == "fixture":
        admission = _flip_byte(admission, 1)
    req_r, req_w = os.pipe()
    reply_r, reply_w = os.pipe()
    try:
        with TemporaryFile() as inputs:
            inputs.write(data)
            inputs.seek(0)
            with Popen(
                [composed_native_probe, "refresh-client-v1", str(req_w), str(reply_r), "--packed-inputs",
                 f"--post-mlp-gain-42={arm}"], stdin=inputs, stdout=PIPE, stderr=PIPE, pass_fds=(req_w, reply_r),
            ) as client:
                try:
                    os.write(reply_w, (b"\x66" if fault == "legacy-marker" else b"\x7b") + admission)
                    if fault == "epoch":
                        echo = _receive_handshake(req_r, len(admission) + 32, 30)
                        assert echo[:-32] == admission
                        wrong_tag = b"0" * 32 if echo[-32:] != b"0" * 32 else b"1" * 32
                        os.write(reply_w, _composed_confirmation(admission, wrong_tag))
                    output, errors = client.communicate(timeout=30)
                    message = b"did not confirm the key epoch" if fault == "epoch" else b"evaluator binding mismatch"
                    assert client.returncode != 0 and not output and message in errors
                    os.set_blocking(req_r, False)
                    with pytest.raises(BlockingIOError):
                        os.read(req_r, 1)
                finally:
                    if client.poll() is None:
                        client.kill()
    finally:
        for fd in (req_r, req_w, reply_r, reply_w):
            os.close(fd)


@pytest.mark.parametrize("fault", ["cross-arm", "challenge", "epoch"])
@pytest.mark.parametrize("arm", ["pre", "pre64"])
def test_composed_native_evaluator_refuses_wrong_peer_before_key_payload(
    composed_native_probe, composed_generated, fault, arm,
):
    data, plans = composed_generated
    req_r, req_w = os.pipe()
    scratch = os.open(os.environ.get("TMPDIR", "/tmp"), os.O_RDONLY | os.O_DIRECTORY)
    try:
        with TemporaryFile() as plan:
            plan.write(plans[arm])
            plan.seek(0)
            with Popen(
                [composed_native_probe, "refresh-evaluator-v1", str(plan.fileno()), str(scratch),
                 "--packed-inputs", f"--post-mlp-gain-42={arm}", "--evaluator-threads=1"],
                stdin=req_r, stdout=PIPE, stderr=PIPE, pass_fds=(plan.fileno(), scratch),
            ) as evaluator:
                try:
                    expected = _composed_admission(data, plans[arm], arm)
                    wire = _receive_handshake(evaluator.stdout.fileno(), 1 + len(expected), 30)
                    assert wire[:-32] == b"\x7b" + expected[:-32]
                    admission, tag = wire[1:], b"1" * 32
                    payload = b"unread key payload"
                    if fault == "cross-arm":
                        os.write(req_w, b"\2" + payload)
                    elif fault == "challenge":
                        os.write(req_w, _flip_byte(admission, len(admission) - 1) + payload)
                    else:
                        os.write(req_w, admission + tag)
                        confirmation = _receive_handshake(evaluator.stdout.fileno(), 65, 2)
                        assert confirmation == _composed_confirmation(admission, tag)
                        identity = pow(5, 32, 2 * 131072).to_bytes(8, "little")
                        os.write(req_w, identity + b"2" * 32 + payload)
                    output, errors = evaluator.communicate(timeout=2)
                    message = b"evaluation key epoch changed" if fault == "epoch" else b"client binding mismatch"
                    assert evaluator.returncode != 0 and not output and message in errors
                    os.set_blocking(req_r, False)
                    assert os.read(req_r, len(payload)) == payload
                finally:
                    if evaluator.poll() is None:
                        evaluator.kill()
    finally:
        for fd in (scratch, req_r, req_w):
            os.close(fd)


@pytest.mark.parametrize("arm", ["pre", "pre64", "mixed-pre", "mixed-pre64"])
def test_composed_native_refuses_reencrypted_skip(composed_native_probe, arm):
    result = run(
        [sys.executable, "-m", "examples.benchmarks.openfhe_post_mlp_gain",
         "--openfhe-probe", composed_native_probe, "--arm", arm],
        env={**os.environ, "PLLM_OPENFHE_TEST_SUBSTITUTE_POST_MLP_REPLAY": "1"},
        capture_output=True, timeout=300,
    )
    assert result.returncode != 0 and not result.stdout
    assert result.stderr.count(b"post-MLP terminal tiles ready peak_rss_bytes=") == 1, result.stderr
    assert b"post-MLP replay ciphertext differs from its phase RMS input" in result.stderr
    assert b"evaluator keys retired peak_rss_bytes=" not in result.stderr
    if arm in ("mixed-pre", "mixed-pre64"):
        assert result.stderr.count(b"post-MLP terminal pair retired peak_rss_bytes=") == 1
        assert b"post-MLP private reply committed" not in result.stderr


def test_mixed_native_offline_private_reply_faults(composed_native_probe, tmp_path):
    result = run([composed_native_probe, "private-reply-check-v1"], cwd=tmp_path, capture_output=True, timeout=30)
    assert result.returncode == 0 and not result.stdout, result.stderr
    assert not list(tmp_path.iterdir())
