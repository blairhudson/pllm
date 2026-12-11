import runpy
import shutil
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from examples.benchmarks import nexus_seal_preflight as gate


QUOTE = {"launch_available_bytes": 11_272_057_760, "temporary_frame_cache_and_disk_bytes": 755_376_128}
BASE = dict(available_estimate_bytes=QUOTE["launch_available_bytes"], pressure="normal",
            swap_used_bytes=300, swapout_pages=10)


@pytest.mark.parametrize("available,pressure,swap,swapouts,reasons", [
    (gate.FLOOR - 1, "normal", 0, 0, "available"),
    (gate.FLOOR, "warning", 0, 0, "pressure"),
    (gate.FLOOR, "critical", 0, 0, "pressure"),
    (gate.FLOOR, "normal", 1, 0, "swap_used_growth"),
    (gate.FLOOR, "normal", 0, 1, "swapouts_changed"),
    (gate.FLOOR, "normal", 0, -1, "swapouts_changed"),
    (0, "critical", 1, 1, "pressure,available,swap_used_growth,swapouts_changed"),
])
def test_sample_refusal(available, pressure, swap, swapouts, reasons):
    sample = dict(available_estimate_bytes=available, pressure=pressure,
                  swap_used_bytes=300 + swap, swapout_pages=10 + swapouts)
    snapshot = Mock(side_effect=[BASE, BASE, sample])
    wait = Mock()
    with pytest.raises(SystemExit) as refusal:
        gate.check(QUOTE, lambda: 755_376_128, snapshot, wait)
    assert str(refusal.value) == (
        f"NEXUS preliminary refusal: reason={reasons} sample=2 available_bytes={available} "
        f"required_bytes=11272057760 pressure={pressure} swap_used_delta_bytes={swap} "
        f"swapout_delta_pages={swapouts}")
    wait.assert_called_once_with(0.25)


def test_equality_and_swap_decrease_pass():
    snapshot = Mock(side_effect=[BASE] + [BASE | {"swap_used_bytes": 299}] * 5)
    wait = Mock()
    gate.check(QUOTE, lambda: 755_376_128, snapshot, wait)
    assert snapshot.call_count == 6
    assert wait.call_args_list == [((0.25,), {})] * 5


@pytest.mark.parametrize("floor,free,reason", [
    (0, 0, "quote"),
    (gate.FLOOR, 755_376_127, "scratch free_bytes=755376127 required_bytes=755376128"),
])
def test_static_refusal_precedes_sampling(floor, free, reason):
    snapshot = Mock()
    with pytest.raises(SystemExit) as refusal:
        gate.check(QUOTE | {"launch_available_bytes": floor}, lambda: free, snapshot, Mock())
    assert str(refusal.value) == f"NEXUS preliminary refusal: reason={reason}"
    snapshot.assert_not_called()


def test_main_invalid_quote_skips_scratch_and_telemetry(monkeypatch):
    monkeypatch.setattr(sys, "argv", [gate.__file__])
    quote = Mock(return_value={"launch_available_bytes": gate.FLOOR - 1})
    monkeypatch.setitem(sys.modules, "examples.benchmarks.qwen_thor_diagonal_attention",
                        SimpleNamespace(nexus_resource_quote=quote))
    snapshot = Mock(side_effect=AssertionError("unexpected telemetry"))
    monkeypatch.setitem(sys.modules, "pllm.runtime.host_swap", SimpleNamespace(host_snapshot=snapshot))
    scratch_dir = Mock(side_effect=AssertionError("unexpected scratch lookup"))
    disk = Mock(side_effect=AssertionError("unexpected disk probe"))
    monkeypatch.setattr(tempfile, "gettempdir", scratch_dir)
    monkeypatch.setattr(shutil, "disk_usage", disk)
    with pytest.raises(SystemExit) as refusal:
        runpy.run_path(gate.__file__, run_name="__main__")
    assert str(refusal.value) == "NEXUS preliminary refusal: reason=quote"
    quote.assert_called_once_with(serial_heads=False)
    scratch_dir.assert_not_called()
    disk.assert_not_called()
    snapshot.assert_not_called()
