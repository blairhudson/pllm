import importlib.util
import sys
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

from examples.benchmarks import qwen_bumblebee_linear as benchmark
from pllm.runtime.framing import decode_frame, encode_frame


@pytest.mark.he
@pytest.mark.skipif(importlib.util.find_spec("tenseal") is None, reason="TenSEAL unavailable")
def test_generated_key_handoff_checks_all_640_rotated_codes():
    report = benchmark.generated_handoff()
    assert (report["input_width"], report["output_width"], report["kv_heads"], report["head_dim"]) == (
        896, 128, 2, 64,
    )
    assert report["evaluator_has_secret_key"] is False
    for phase, positions, exact_outputs in (("prefill", [0, 1, 2, 3], 512), ("decode", [4], 128)):
        result = report["phases"][phase]
        assert result["positions"] == positions
        assert result["exact_outputs"] == exact_outputs
        assert result["legacy_layout_refused"] is True
        assert result["handoff_row_rotations"] == 1
        assert result["rotation_fraction_bits"] == 8
        assert 0 < result["max_abs_signed_code"] <= result["public_signed_bound"] < benchmark.MODULUS // 2


@pytest.fixture(params=[
    ("prefill", "positions", 0, False),
    ("prefill", "positions", 1, 1.0),
    ("prefill", "shape", 0, True),
    ("prefill", "shape", 2, 4.0),
    ("decode", "positions", 0, 4.0),
    ("decode", "shape", 2, True),
    ("decode", "shape", 3, 64.0),
])
def malformed_integer_header(request):
    phase, field, index, value = request.param
    header = benchmark._generated_header(phase)
    header[field][index] = value
    # Ordinary equality accepts this substitution; the wire contract must not.
    assert header == benchmark._generated_header(phase)
    return phase, header


def test_evaluator_refuses_non_integer_header_before_share_math(monkeypatch, malformed_integer_header):
    phase, header = malformed_integer_header
    server = Mock(has_secret_key=False)
    server.evaluate_to_shares.return_value = ([b"response"], np.zeros((4, 128), dtype=np.uint32))
    rotate = Mock(return_value=np.zeros((4, 128), dtype=np.int64))
    monkeypatch.setattr(benchmark, "TiledBFVServer", Mock(return_value=server))
    monkeypatch.setattr(benchmark, "_rotate_codes", rotate)
    control, oracle = MagicMock(), MagicMock()
    requests = [(header, [b"malformed request"])]
    if phase == "decode":
        requests.insert(0, (benchmark._generated_header("prefill"), [b"valid prefill request"]))
    control.recv.side_effect = requests

    with pytest.raises(ValueError, match="K layout and position schedule"):
        benchmark._evaluate(control, oracle, b"context", None, [(None,) * 3] * len(requests), guarded_handoff=True)

    if phase == "prefill":
        server.evaluate_to_shares.assert_not_called()
        rotate.assert_not_called()
        control.send.assert_called_once_with({"ready": True, "secret_key": False})
        oracle.send_bytes.assert_not_called()
    else:
        server.evaluate_to_shares.assert_called_once_with([b"valid prefill request"], guarded_handoff=True)
        rotate.assert_called_once()
        assert control.send.call_count == 2
        oracle.send_bytes.assert_called_once()
        assert decode_frame(oracle.send_bytes.call_args.args[0]).header == benchmark._generated_header("prefill")


def test_oracle_refuses_non_integer_header_before_share_math(monkeypatch, malformed_integer_header):
    phase, header = malformed_integer_header
    rows = len(benchmark.GENERATED_PHASES[phase])
    client = np.zeros((rows, 128), dtype=np.int64)
    frame = encode_frame(header, bytes(4 * client.size))
    rotate = Mock(wraps=benchmark._rotate_codes)
    monkeypatch.setattr(benchmark, "_rotate_codes", rotate)

    with pytest.raises(ValueError, match="K layout, position schedule or length"):
        benchmark._terminal_key_codes(client, frame, phase, (None,) * 3)

    rotate.assert_not_called()


@pytest.mark.he
@pytest.mark.skipif(importlib.util.find_spec("tenseal") is None, reason="TenSEAL unavailable")
def test_generated_handoff_late_malformed_decode_publishes_nothing(monkeypatch, tmp_path, capfd):
    output = tmp_path / "handoff.json"
    monkeypatch.setattr(sys, "argv", ["qwen_bumblebee_linear", "--generated-handoff", "--output", str(output)])
    terminal = benchmark._terminal_key_codes
    check_codes = Mock(wraps=benchmark._check_generated_codes)
    monkeypatch.setattr(benchmark, "_check_generated_codes", check_codes)

    def corrupt_decode_header(client_share, provider_frame, phase, rotation):
        if phase == "decode":
            frame = decode_frame(provider_frame)
            frame.header["positions"][0] = 4.0
            provider_frame = encode_frame(frame.header, frame.payload)
        return terminal(client_share, provider_frame, phase, rotation)

    monkeypatch.setattr(benchmark, "_terminal_key_codes", corrupt_decode_header)

    with pytest.raises(ValueError, match="K layout, position schedule or length"):
        benchmark.main()

    check_codes.assert_called_once()
    assert check_codes.call_args.args[6] == (0, 1, 2, 3)
    assert check_codes.call_args.args[0].size == 512
    assert list(tmp_path.iterdir()) == []
    captured = capfd.readouterr()
    assert captured.out == captured.err == ""


@pytest.mark.parametrize(
    "change, error",
    [
        ({"shape": [1, 14, 4, 64]}, "K layout"),
        ({"positions": [1, 2, 3, 4]}, "position schedule"),
        ({}, "requires a share-local RoPE plan"),
    ],
)
def test_evaluator_refuses_wrong_key_schedule_before_output(monkeypatch, change, error):
    server = Mock(has_secret_key=False)
    monkeypatch.setattr(benchmark, "TiledBFVServer", Mock(return_value=server))
    control, oracle = MagicMock(), MagicMock()
    control.recv.return_value = (benchmark._generated_header("prefill") | change, [])

    with pytest.raises(ValueError, match=error):
        benchmark._evaluate(control, oracle, b"context", None, [None], guarded_handoff=True)

    server.evaluate_to_shares.assert_not_called()
    control.send.assert_called_once_with({"ready": True, "secret_key": False})
    oracle.send_bytes.assert_not_called()


def test_evaluator_refuses_incomplete_provider_share_before_output(monkeypatch):
    server = Mock(has_secret_key=False)
    server.evaluate_to_shares.return_value = ([b"response"], np.zeros((3, 128), dtype=np.uint32))
    monkeypatch.setattr(benchmark, "TiledBFVServer", Mock(return_value=server))
    control, oracle = MagicMock(), MagicMock()
    control.recv.return_value = (benchmark._generated_header("prefill"), [b"request"])
    rotation, *_ = benchmark._generated_rotation(np.ones((128, 2), dtype=np.int8), np.ones(128), (0, 1, 2, 3))

    with pytest.raises(ValueError, match="incomplete rotated BFV share"):
        benchmark._evaluate(control, oracle, b"context", None, [rotation], guarded_handoff=True)

    control.send.assert_called_once_with({"ready": True, "secret_key": False})
    oracle.send_bytes.assert_not_called()


@pytest.mark.parametrize(
    "change, columns, client_present, error",
    [
        ({"shape": [1, 14, 1, 64]}, 128, True, "K layout"),
        ({"positions": [5]}, 128, True, "position schedule"),
        ({}, 127, True, "length"),
        ({}, 128, False, "incomplete rotated BFV share"),
    ],
)
def test_oracle_refuses_wrong_layout_schedule_or_incomplete_pair(change, columns, client_present, error):
    client = np.zeros((1, 128), dtype=np.int64) if client_present else None
    header = benchmark._generated_header("decode") | change
    frame = encode_frame(header, bytes(4 * columns))
    with pytest.raises(ValueError, match=error):
        benchmark._terminal_key_codes(client, frame, "decode", (None,) * 3)


def test_independent_oracle_rejects_shifted_coefficients_and_false_scale_or_bound():
    weights = np.ones((128, 2), dtype=np.int8)
    activation = np.array([[13, -6]], dtype=np.int8)
    scales = np.exp2(-(4 + np.arange(128) % 3)).astype(np.float32)
    rotation, output_scales, bits, bound = benchmark._generated_rotation(weights, scales, (4,))
    dot = activation.astype(np.int64) @ weights.astype(np.int64).T
    correct = benchmark._rotate_codes(dot, *rotation)
    correct[correct > benchmark.MODULUS // 2] -= benchmark.MODULUS
    activation_scales = np.array([1 / 32])
    benchmark._check_generated_codes(
        correct, activation, weights, activation_scales, scales, output_scales, (4,), bits, bound,
    )

    shifted_rotation, _, _, _ = benchmark._generated_rotation(weights, scales, (5,))
    shifted = benchmark._rotate_codes(dot, *shifted_rotation)
    shifted[shifted > benchmark.MODULUS // 2] -= benchmark.MODULUS
    with pytest.raises(AssertionError, match="Arrays are not equal"):
        benchmark._check_generated_codes(
            shifted, activation, weights, activation_scales, scales, output_scales, (4,), bits, bound,
        )
    with pytest.raises(ValueError, match="output scale"):
        benchmark._check_generated_codes(
            correct, activation, weights, activation_scales, scales, output_scales * 2, (4,), bits, bound,
        )
    with pytest.raises(ValueError, match="no-wrap bound"):
        benchmark._check_generated_codes(
            correct, activation, weights, activation_scales, scales, output_scales,
            (4,), bits, benchmark.MODULUS,
        )
