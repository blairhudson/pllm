from fractions import Fraction
import os
from subprocess import run
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from examples.benchmarks import openfhe_post_mlp_42 as control
from examples.benchmarks import openfhe_rms_stage_diagnostic as diagnostic
from pllm.runtime import host_swap
from pllm.runtime.benchmark_resources import ExecutionResourceScope


def test_post_mlp_fixture_checks_endpoints_and_prices_held_outputs():
    data, plan, expected, schedule = control.fixture()
    low, high = control.REPEATED_CONTROL
    endpoints = schedule["scaled_energies"][0]
    assert low <= endpoints[0] < low + 1e-15 < endpoints[1]
    assert endpoints[2] < high - 1e-15 < endpoints[-1] <= high
    slots = np.frombuffer(data, dtype="<f8").reshape(2, control.WIDTH, control.STRIDE)
    for phase in slots:
        control._row_preflight(phase[:, :control.ROWS].T)
        assert not phase[:, control.ROWS:].any()
    assert [q["operations"] for q in schedule["rms"]] == [114, 114]
    assert [q["live_towers"] for q in schedule["rms"]] == [193, 193]
    assert [q["live_towers"] for q in schedule["rms_with_original_retained_skip"]] == [213, 213]
    assert schedule["tower_path"] == [20, 10, 9, 4, 3, 2]
    quote = control.resource_quote(data, plan, schedule)
    assert quote["peak_evaluation_live_towers_including_held_results"] == 205
    assert quote["original_peak_evaluation_live_towers_with_retained_skip"] == 225
    assert quote["additional_request_wire_bytes"] == 83_886_096
    assert quote["replay_binding_allowance_bytes"] == 16_384
    assert quote["estimated_peak_bytes"] == 5_286_486_325
    assert control.verify(expected.astype("<f8").tobytes(), expected)["checked_terminal_slots"] == 16_384


def test_clear_rms_stage_diagnostic_localizes_reduction_and_mask_errors():
    for phase in diagnostic.clear_report()["phases"]:
        final = phase["masked_vs_ideal_rms"]
        assert max(final["relative_l2_per_row"]) < control.RELATIVE_TARGET
        assert final["padding_max_abs"] == 0
        assert max(phase["reduction_active_row_spread"]) < 1e-14

    data, plan, expected, _ = control.fixture()
    clear, gamma = diagnostic._clear_stages(data, plan)
    observed = clear.copy()
    observed[0, 1, 0] += 1e-5  # one feature in the otherwise broadcast reduction
    observed[1, 3, control.ROWS] += 2e-7  # one masked output padding slot
    reduction, mask = diagnostic._summarize(observed, clear, gamma, expected[:, 0])
    assert reduction["reduction_active_row_spread"][0] == pytest.approx(1e-5)
    assert reduction["mask_vs_decoded_pre_mask"]["padding_max_abs"] == 0
    assert mask["reduction_vs_decoded_square_sum"]["padding_max_abs"] == 0
    assert mask["mask_vs_decoded_pre_mask"]["padding_max_abs"] == 2e-7


@pytest.mark.parametrize("side", [0, 1])
def test_post_mlp_refuses_outside_either_endpoint(side):
    low, high = control.REPEATED_CONTROL
    energy = (low - 2**-20, high + 2**-20)[side]
    rows = control._generated_rows([energy] * control.ROWS, phase=0)
    with pytest.raises(ValueError, match="energy outside"):
        control._oracle(rows, np.ones(control.WIDTH), [np.eye(control.WIDTH)] * 3)


def _upper_endpoint_fixture():
    value = float.fromhex("0x1.947097c36ce23p-6")
    rows = np.full((control.ROWS, control.WIDTH), value)
    assert 256 * (Fraction(value)**2 + Fraction(1e-6)) > Fraction(5, 32)
    return rows


def test_post_mlp_refuses_false_admission_at_row_preflight():
    rows = _upper_endpoint_fixture()
    with pytest.raises(ValueError, match="outside or uncertain"):
        control._row_preflight(rows)
    # This step inside the endpoint is still too close to certify.
    inward = np.nextafter(rows, 0.0)
    assert 256 * (Fraction(float(inward[0, 0]))**2 + Fraction(1e-6)) < Fraction(5, 32)
    with pytest.raises(ValueError, match="outside or uncertain"):
        control._row_preflight(inward)


@pytest.mark.skipif(not os.environ.get("PLLM_OPENFHE_POST_MLP_PROBE"), reason="requires the frozen post-MLP probe")
def test_post_mlp_native_client_refuses_false_admission_before_role_io():
    rows = control._pack(_upper_endpoint_fixture()).astype("<f8").tobytes()
    proc = run(
        [os.environ["PLLM_OPENFHE_POST_MLP_PROBE"], "refresh-client-v1",
         "2147483647", "2147483647", "--packed-inputs", "--post-mlp-42"],
        input=rows * 2, capture_output=True, timeout=10, check=False,
    )
    assert proc.returncode != 0 and not proc.stdout
    assert b"generated post-MLP input energy outside or uncertain at the fixed domain" in proc.stderr


@pytest.mark.skipif(not os.environ.get("PLLM_OPENFHE_POST_MLP_PROBE"), reason="requires the frozen post-MLP probe")
def test_post_mlp_native_rejects_same_plaintext_reencrypted_replay():
    proc = run(
        [sys.executable, "-m", "examples.benchmarks.openfhe_post_mlp_42",
         "--openfhe-probe", os.environ["PLLM_OPENFHE_POST_MLP_PROBE"]],
        env={**os.environ, "PLLM_OPENFHE_TEST_SUBSTITUTE_POST_MLP_REPLAY": "1"},
        capture_output=True, timeout=300, check=False,
    )
    assert proc.returncode != 0
    assert proc.stderr.count(b"post-MLP terminal tiles ready peak_rss_bytes=") == 1, proc.stderr
    assert b"post-MLP replay ciphertext differs from its phase RMS input" in proc.stderr, proc.stderr
    assert b"evaluator keys retired peak_rss_bytes=" not in proc.stderr
    assert not proc.stdout


@pytest.mark.parametrize(("phase", "output", "slot", "error", "message"), [
    (0, 0, 0, 1e-5, "RMS"),
    (1, 0, 4, 1e-6, "RMS"),
    (1, 1, 4, 1e-4, "MLP"),
    (1, 1, 0, np.nan, "nonfinite"),
])
def test_post_mlp_checks_each_terminal_bound(phase, output, slot, error, message):
    _, _, expected, _ = control.fixture()
    actual = expected.astype("<f8")
    actual[phase, output, slot] += error
    with pytest.raises(ValueError, match=message):
        control.verify(actual.tobytes(), expected)


@pytest.mark.parametrize("fault", [None, "role", "oracle", "retire"])
def test_post_mlp_publishes_only_after_final_handoff(monkeypatch, capsys, tmp_path, fault):
    from tests.test_ckks_backend import _refresh_observation

    monkeypatch.setattr(host_swap, "host_snapshot", lambda: _refresh_observation(26))
    monkeypatch.setattr(control.shutil, "disk_usage", lambda _: SimpleNamespace(free=4 << 30))
    _, _, expected, _ = control.fixture()
    probe = tmp_path / "probe"
    probe.touch()
    monkeypatch.setattr("sys.argv", ["post-mlp", "--openfhe-probe", str(probe)])

    def run_roles(binary, data, **settings):
        assert binary == probe and settings["resources"] is not None
        assert settings["post_mlp_42"] and settings["continuation_evaluator_threads"] == 1
        assert not capsys.readouterr().out
        if fault == "role":
            raise RuntimeError("injected role failure")
        if fault == "oracle":
            return np.zeros_like(expected).astype("<f8").tobytes()
        return expected.astype("<f8").tobytes()

    monkeypatch.setattr(control, "run_roles", run_roles)
    if fault == "retire":
        def retire(scope, *, _check):
            raise RuntimeError("injected retirement failure")

        monkeypatch.setattr(ExecutionResourceScope, "_retire", retire)
    if fault is None:
        control.main()
        assert '"checked_terminal_slots": 16384' in capsys.readouterr().out
    else:
        with pytest.raises((RuntimeError, ValueError), match="injected|output bounds"):
            control.main()
        assert not capsys.readouterr().out
