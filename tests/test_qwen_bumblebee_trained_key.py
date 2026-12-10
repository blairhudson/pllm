import numpy as np
import pytest

from examples.benchmarks import qwen_bumblebee_trained_key as trained
from pllm.runtime.framing import encode_frame
from pllm.runtime.quantization import quantize_weight_per_row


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


@pytest.mark.he
def test_live_full_width_key_with_bias_and_rotary():
    pytest.importorskip("tenseal")
    rng = np.random.default_rng(711)
    activation = rng.normal(0, 0.4, (2, trained.WIDTH)).astype(np.float32)
    weights = rng.normal(0, 0.025, (trained.CHANNELS, trained.WIDTH)).astype(np.float32)
    bias = rng.normal(0, 0.2, trained.CHANNELS).astype(np.float32)
    report = trained._run_projection(activation, weights, bias, (("prefill", 0), ("decode", 4)))
    assert report["key_shape"] == (1, trained.HEADS, 2, trained.DIM)
    assert report["exact_terminal_codes_checked"] == 2 * trained.CHANNELS
    assert report["max_abs_error_vs_float_projection_and_rope"] < 0.03
    assert report["pack_automorphisms_per_row"] == 767
    assert [(r["phase"], r["position"]) for r in report["rows"]] == [("prefill", 0), ("decode", 4)]
    assert all(r["masked_reply_noise_bits"] > 0 for r in report["rows"])
