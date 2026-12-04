"""Cross-check the framework's resource reader against macOS vm_stat."""

import subprocess
import sys

import pytest

from pllm.runtime.host_swap import COUNTER_SOURCE, host_snapshot


@pytest.mark.skipif(sys.platform != "darwin", reason="Darwin independent OS reader")
def test_actual_counter_matches_independent_vm_stat():
    def swapouts():
        output = subprocess.check_output(["/usr/bin/vm_stat"], text=True, timeout=5)
        for line in output.splitlines():
            if line.startswith("Swapouts:"):
                return int(line.split(":", 1)[1].strip().rstrip("."))
        pytest.fail("vm_stat did not report Swapouts")

    before = swapouts()
    sample = host_snapshot()
    after = swapouts()
    assert before <= sample["swapout_pages"] <= after
    assert sample["swapout_bytes"] == sample["swapout_pages"] * sample["page_bytes"]
    assert sample["counter_source"] == COUNTER_SOURCE
