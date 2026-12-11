from functools import reduce
from types import SimpleNamespace

import numpy as np
import pytest

from examples.benchmarks import openfhe_post_mlp_42 as control
from pllm.runtime import host_swap
from pllm.runtime.benchmark_resources import ExecutionResourceScope


def test_post_mlp_fixture_checks_endpoints_and_prices_held_outputs():
    data, plan, expected, schedule = control.fixture()
    low, high = control.REPEATED_CONTROL
    endpoints = schedule["scaled_energies"][0]
    assert low <= endpoints[0] < low + 1e-15 < endpoints[1]
    assert endpoints[2] < high - 1e-15 < endpoints[-1] <= high
    # The native client uses a sequential sum; check its binary64 form too.
    slots = np.frombuffer(data, dtype="<f8").reshape(2, control.WIDTH, control.STRIDE)
    for phase in slots:
        for row in phase[:, :control.ROWS].T:
            squares = reduce(float.__add__, (float(value) * float(value) for value in row), 0.0)
            assert low <= 256 * (squares / control.WIDTH + 1e-6) <= high
        assert not phase[:, control.ROWS:].any()
    assert [q["operations"] for q in schedule["rms"]] == [114, 114]
    assert [q["live_towers"] for q in schedule["rms"]] == [193, 193]
    assert schedule["tower_path"] == [20, 10, 9, 4, 3, 2]
    quote = control.resource_quote(data, plan, schedule)
    assert quote["peak_evaluation_live_towers_including_held_results"] == 205
    assert quote["estimated_peak_bytes"] == 5_234_037_045
    assert control.verify(expected.astype("<f8").tobytes(), expected)["checked_terminal_slots"] == 16_384


@pytest.mark.parametrize("side", [0, 1])
def test_post_mlp_refuses_outside_either_endpoint(side):
    low, high = control.REPEATED_CONTROL
    energy = (low - 2**-20, high + 2**-20)[side]
    rows = control._generated_rows([energy] * control.ROWS, phase=0)
    with pytest.raises(ValueError, match="energy outside"):
        control._oracle(rows, np.ones(control.WIDTH), [np.eye(control.WIDTH)] * 3)


def test_post_mlp_accepts_exact_endpoints_only_on_the_inside():
    low, high = control.REPEATED_CONTROL
    control._require_energy(np.array([low, high]))
    for outside in (np.nextafter(low, -np.inf), np.nextafter(high, np.inf)):
        with pytest.raises(ValueError, match="energy outside"):
            control._require_energy(np.array([outside]))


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
