import json
import struct
import subprocess
import sys

import numpy as np
import pytest

from examples.benchmarks import qwen_bumblebee_trained_key as trained
from pllm.runtime.framing import encode_frame
from pllm.runtime.quantization import quantize_weight_per_row
from pllm.runtime.host_swap import host_snapshot


@pytest.mark.parametrize("change", [
    {"phase": "prefill"}, {"positions": [3]}, {"positions": [4.0]},
    {"channels": 64}, {"key_shape": [1, 2, True, 64]}, {"first_coefficient": False},
])
def test_key_share_frame_binds_exact_decode_layout(change):
    kind = "rotated_provider_key"
    header = trained._header(kind, "decode", 4)
    raw = bytes(trained.SHARE_BYTES)
    frame = encode_frame(header | change, raw)
    with pytest.raises(ValueError, match="phase, position or layout"):
        trained._payload(frame, kind, "decode", 4, len(raw))
    assert trained._payload(encode_frame(header, raw), kind, "decode", 4, len(raw)) == raw


def test_share_local_head_split_preserves_full_width_residues():
    modulus = trained.MODULUS
    plain = np.arange(trained.CHANNELS, dtype=np.int64) - trained.DIM
    mask = np.arange(trained.CHANNELS, dtype=np.int64) + modulus - trained.CHANNELS
    client = ((plain - mask) % modulus).astype("<u4").reshape(1, -1)
    provider = mask.astype("<u4").reshape(1, -1)
    restored = trained._open_terminal(trained._key_layout(client), trained._key_layout(provider))
    np.testing.assert_array_equal(restored[0, 0, 0], plain[:trained.DIM])
    np.testing.assert_array_equal(restored[0, 1, 0], plain[trained.DIM:])
    with pytest.raises(ValueError, match="invalid coefficient share geometry"):
        trained._key_layout(provider.astype(np.float32))


def test_bias_is_in_range_before_encrypted_projection():
    weights = quantize_weight_per_row(np.ones((trained.CHANNELS, 4), dtype=np.float32), bits=8)
    bias = np.full(trained.CHANNELS, 1 / 32, dtype=np.float32)
    _, _, _, codes, bound = trained._biased_plan(weights, bias, 1 / 32, 4)
    np.testing.assert_array_equal(codes, np.full_like(codes, 127))
    assert 0 < 2 * bound < trained.MODULUS
    with pytest.raises(ValueError, match="cannot be safely encoded"):
        trained._biased_plan(weights, bias, 2.0 ** -50, 4)


def test_operator_quote_keeps_source_process_and_policy_limits_distinct():
    quote = trained.resource_quote()
    assert quote["phase_live_bytes_estimate"]["checkpoint_slice"] > trained.CHECKPOINT_BYTES
    assert max(quote["phase_live_bytes_estimate"].values()) < sum(quote["process_peak_bytes_estimate"].values())
    assert quote["aggregate_peak_with_25_percent_margin_bytes"] < trained.TRAINED_POLICY.aggregate_rss_bytes
    assert trained.TRAINED_POLICY.launch_available_bytes == 24 << 30
    assert trained.TRAINED_POLICY.ongoing_available_bytes == 16 << 30
    assert trained.TRAINED_POLICY.allowed_swap_growth_bytes == 0


@pytest.fixture
def admitted_darwin(monkeypatch):
    if sys.platform != "darwin":
        pytest.skip("ordinary Darwin resource policy")
    from pllm.runtime import host_swap

    snapshot = host_snapshot()
    snapshot["available_estimate_bytes"] = 32 << 30
    snapshot["physical_total_bytes"] = max(snapshot["physical_total_bytes"], 32 << 30)
    snapshot["inactive_count"] = (32 << 30) // snapshot["page_bytes"] - snapshot["free_count_including_speculative"]
    snapshot["pressure"] = "normal"
    monkeypatch.setattr(host_swap, "host_snapshot", lambda: snapshot.copy())


def test_owned_process_and_exclusive_publication(tmp_path, admitted_darwin):
    output = tmp_path / "result.json"

    def run(resources):
        proc = resources.launch(subprocess.Popen, [sys.executable, "-c", "print(41)"],
                                stdout=subprocess.PIPE)
        assert resources.communicate(proc, timeout=5)[0] == b"41\n"
        resources.observe()
        return {"value": 42}

    trained._controlled_report(output, trained.TRAINED_POLICY, run)
    report = json.loads(output.read_bytes())
    assert report["complete"] and report["value"] == 42
    assert report["resource_policy"]["sampled_peak_aggregate_rss_bytes"] > 0
    with pytest.raises(FileExistsError):
        trained._controlled_report(output, trained.TRAINED_POLICY, run)
    assert json.loads(output.read_bytes()) == report

    raced = tmp_path / "raced.json"

    def concurrent_publication(resources):
        raced.write_bytes(b"other writer")
        return {}

    with pytest.raises(FileExistsError):
        trained._controlled_report(raced, trained.TRAINED_POLICY, concurrent_publication)
    assert raced.read_bytes() == b"other writer"
    assert set(tmp_path.iterdir()) == {output, raced}


def test_transport_rejects_oversized_prefix_and_truncated_body():
    for length, body, error in [(3, b"", ValueError), (2, b"x", EOFError)]:
        left, right = trained.socket.socketpair()
        with left, right:
            right.setblocking(False)
            left.sendall(struct.pack("!I", length) + body)
            left.shutdown(trained.socket.SHUT_WR)
            with pytest.raises(error):
                trained._receive(right, 2)


@pytest.mark.he
def test_live_full_width_key_with_bias_and_rotary(tmp_path, admitted_darwin, monkeypatch):
    pytest.importorskip("tenseal")

    def refuse_checkpoint(*args, **kwargs):
        pytest.fail("generated BFV control entered checkpoint mode")

    monkeypatch.setattr(trained, "resolve_huggingface_source", refuse_checkpoint)
    monkeypatch.setattr(trained, "benchmark", refuse_checkpoint)
    rng = np.random.default_rng(711)
    activation = rng.normal(0, 0.4, (2, trained.WIDTH)).astype(np.float32)
    weights = rng.normal(0, 0.025, (trained.CHANNELS, trained.WIDTH)).astype(np.float32)
    bias = rng.normal(0, 0.2, trained.CHANNELS).astype(np.float32)
    output = tmp_path / "generated-key.json"

    def run(resources):
        launched = []
        launch = resources.launch
        open_terminal = trained._open_terminal

        def track_launch(*args, **kwargs):
            process = launch(*args, **kwargs)
            launched.append(process)
            return process

        def verify_retirement(*args):
            provider, = launched
            assert provider.returncode == 0
            assert resources._scopefull.records["retire"].action_ack
            return open_terminal(*args)

        monkeypatch.setattr(resources, "launch", track_launch)
        monkeypatch.setattr(trained, "_open_terminal", verify_retirement)
        return trained._run_projection(
            activation, weights, bias, (("prefill", 0), ("decode", 4)), resources=resources,
        )

    trained._controlled_report(output, trained.TRAINED_POLICY, run)
    report = json.loads(output.read_bytes())
    assert report["complete"]
    assert report["key_shape"] == [1, trained.HEADS, 2, trained.DIM]
    assert report["exact_terminal_codes_checked"] == 2 * trained.CHANNELS
    assert report["max_abs_error_vs_float_projection_and_rope"] < 0.03
    assert report["pack_automorphisms_per_row"] == 767
    assert [(r["phase"], r["position"]) for r in report["rows"]] == [("prefill", 0), ("decode", 4)]
    assert all(r["masked_reply_noise_bits"] > 0 for r in report["rows"])
