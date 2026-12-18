"""Generated numeric and optional native integration regressions."""

import os
from pathlib import Path

import pytest

from examples.benchmarks.sigma_mlp_island import activation_q12, compare, oracle


def test_signed_floor_and_real_tail_change_the_oracle():
    assert activation_q12(-1, 1 << 24) == -31
    assert activation_q12(1 << 24, -1) == -1
    assert activation_q12(48 << 24, -128 << 24) == -48 * 128 * 4096
    assert oracle(2, 256) != oracle(2, 257)
    assert oracle(2, 512) != oracle(2, 513)


@pytest.mark.parametrize(("rows", "lanes", "batch"), [(1, 1, 2), (2, 513, 4)])
def test_generated_native_island(rows, lanes, batch):
    binary = os.environ.get("PLLM_SIGMA_MLP_ISLAND_BINARY")
    if binary is None:
        pytest.skip("set PLLM_SIGMA_MLP_ISLAND_BINARY to the built native example")
    report = compare(Path(binary), rows, lanes, batch)
    assert report["arms"][2]["client_bytes"] < report["arms"][0]["client_bytes"]
    assert report["arms"][2]["all_link_bytes"] < report["arms"][0]["all_link_bytes"]
    if lanes > 1:
        assert report["arms"][3]["sequential_peer_waits"] < report["arms"][2]["sequential_peer_waits"]
