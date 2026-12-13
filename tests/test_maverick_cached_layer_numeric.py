from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from fractions import Fraction
import hashlib
from io import BytesIO
import json
import os
import struct
from threading import Event

import numpy as np
import pytest

from benchmarks.research import maverick_cached_layer_numeric as numeric
from benchmarks.research.maverick_cached_layer_numeric import (
    _certify_generated_qkv,
    _generated_qkv_request,
    authenticate,
    certified_projection,
    q16_to_bf16_words,
)
from pllm.runtime._authenticated_safetensors import _Bf16RowBinding, _Bf16RowSpan
from pllm.runtime._authenticated_source_file import _AuthenticatedSourceFile


def test_signed_tile_lifts_are_summed_without_a_whole_dot_field_limit():
    weights = np.full((64, 128), 3000, dtype=np.int64)
    inputs = np.stack([weights[0], -weights[0]])
    output, stats = certified_projection(weights, inputs)
    np.testing.assert_array_equal(output[:, 0], [1_152_000_000, -1_152_000_000])
    assert stats["tile_absolute_bound_max"] == 576_000_000
    assert stats["whole_dot_uncertified_rows"] == output.size

    with pytest.raises(ValueError, match="tile lacks a signed no-wrap certificate"):
        certified_projection(weights * 2, inputs)


def test_q16_to_bf16_rounds_once_at_signed_midpoints():
    sums = np.array([0, 65536, -65536, 16842751, 16842752, 16842753, -16842753])
    expected = [0, 0x3F80, 0xBF80, 0x4380, 0x4380, 0x4381, 0xC381]
    np.testing.assert_array_equal(q16_to_bf16_words(sums), expected)


def test_capture_validates_selected_and_unselected_bytes_before_returning():
    source = b"abcdef"
    lock = {"path": "fixture", "size": len(source), "sha256": hashlib.sha256(source).hexdigest()}
    regions = [(4, 2), (1, 2)]
    assert authenticate(BytesIO(source), lock, regions) == {(1, 2): b"bc", (4, 2): b"ef"}

    for tampered in (b"abcdeX", b"Xbcdef", source + b"X"):
        with pytest.raises(ValueError, match="file identity mismatch"):
            authenticate(BytesIO(tampered), lock, regions)
    with pytest.raises(ValueError, match="overlapping capture"):
        authenticate(BytesIO(source), lock, [(1, 4), (4, 2)])


@pytest.fixture
def generated_qkv(tmp_path):
    # Independent fixture bytes and claimed plan; the consumer owns its frozen pins.
    tensors = (
        ("q", 3, (0x3F80, 0xC000, 0x3E80), 0x37C0),
        ("k", 17, (0xBF00, 0x3FC0, 0x3F00), 0xB820),
        ("v", 61, (0x4000, 0x3E00, 0xBF80), 0x3F81),
    )
    config = b'{"fixture":"maverick-generated-qkv","hidden_size":64,"attention_bias":true}'
    header, payload, plan = {}, bytearray(), []
    frames, bias_offsets = [], []
    for projection, output, weight, bias in tensors:
        producer = f"layer.0.{projection}_proj"
        prefix = f"model.layers.0.self_attn.{projection}_proj"
        for role, shape, stride, codes in (
            ("weight", (64, 64), 128, weight), ("bias", (64,), 2, (bias,)),
        ):
            name = f"{prefix}.{role}"
            start = len(payload)
            payload.extend(bytes(64 * stride))
            raw = struct.pack(f"<{len(codes)}H", *codes)
            offset = start + stride * output
            payload[offset:offset + len(raw)] = raw
            header[name] = dict(dtype="BF16", shape=shape, data_offsets=[start, len(payload)])
            plan.append((producer, "decode", role, name, "BF16-LE-C", shape, output, 1))
            frames.append(raw.ljust(stride, b"\0"))
            if role == "bias":
                bias_offsets.append(offset)
    metadata = json.dumps(header, separators=(",", ":")).encode().ljust(1024)
    path = tmp_path / "generated-maverick-qkv.safetensors"
    shard = struct.pack("<Q", len(metadata)) + metadata + payload
    path.write_bytes(shard)
    claim = _Bf16RowBinding(
        "c" * 40, hashlib.sha256(config).digest(),
        hashlib.sha256(json.dumps(plan, separators=(",", ":")).encode()).digest(),
        path.name, len(shard), hashlib.sha256(shard).digest(),
        tuple((name, spec["shape"], "BF16") for name, spec in header.items()),
        tuple(_Bf16RowSpan(*record) for record in plan),
    )
    return claim, tuple(frames), path, 8 + len(metadata) + bias_offsets[1]


def test_generated_qkv_certifies_exact_words_after_retirement(tmp_path, monkeypatch, generated_qkv):
    claim, frames, _, _ = generated_qkv
    request = _generated_qkv_request(tmp_path, claim)
    close, finish = _AuthenticatedSourceFile.close, numeric._certify_qkv_frames
    checked, closes = [], []

    def record_close(owner):
        closed = close(owner)
        closes.append(closed)
        return closed

    def check_frames(received, inputs):
        assert closes == [True]
        assert received == frames
        checked.append(True)
        return finish(received, inputs)

    monkeypatch.setattr(_AuthenticatedSourceFile, "close", record_close)
    monkeypatch.setattr(numeric, "_certify_qkv_frames", check_frames)
    inputs = np.zeros((1, 64))
    q8_inputs = (129, -16, 257)
    inputs[0, :3] = [Fraction(code, 256) for code in q8_inputs]

    # Independent scalar Q8 dot and ties-even Q16 bias from exact rationals.
    q8_weights = ((256, -512, 64), (-128, 384, 128), (512, 32, -256))
    bias_q16 = (Fraction(3, 2), Fraction(-5, 2), Fraction(66048))
    expected_sums = tuple(
        sum(x * w for x, w in zip(q8_inputs, row, strict=True)) + round(bias)
        for row, bias in zip(q8_weights, bias_q16, strict=True)
    )

    def round_bf16(value):
        # These Q16 results are exactly representable in binary32.
        fraction = Fraction(value, 65536)
        assert Fraction(float(fraction)) == fraction
        bits, = struct.unpack("<I", struct.pack("<f", float(fraction)))
        high, low = divmod(bits, 65536)
        return high + (low > 32768 or low == 32768 and high % 2 == 1)

    assert expected_sums[2] == 65792  # Exactly halfway between BF16 1 and its successor.
    assert _certify_generated_qkv(request, inputs) == (
        expected_sums, tuple(map(round_bf16, expected_sums)),
    )
    with pytest.raises(ValueError, match="already spent"):
        _certify_generated_qkv(request, inputs)
    assert checked == closes == [True]


@pytest.mark.parametrize("fault", [
    "qk_weights", "kv_biases", "row", "producer", "phase", "role", "layout", "config", "plan",
])
def test_generated_qkv_refuses_semantic_substitution_before_open(
    tmp_path, monkeypatch, generated_qkv, fault,
):
    claim, _, _, _ = generated_qkv
    spans = list(claim.spans)
    if fault in ("qk_weights", "kv_biases"):
        a, b = (0, 2) if fault == "qk_weights" else (3, 5)
        spans[a], spans[b] = replace(spans[a], name=spans[b].name), replace(spans[b], name=spans[a].name)
    elif fault in ("row", "producer", "phase", "role", "layout"):
        edits = {
            "row": {"first_row": 4}, "producer": {"operation": "layer.1.q_proj"},
            "phase": {"phase": "prefill"}, "role": {"role": "bias"}, "layout": {"layout": "BF16-LE-F"},
        }
        spans[0] = replace(spans[0], **edits[fault])
    else:
        claim = replace(claim, **{f"{fault}_sha256": bytes(32)})

    def unexpected_open(*_args, **_kwargs):
        pytest.fail("mismatched generated claim opened the shard")

    monkeypatch.setattr(os, "open", unexpected_open)
    if fault == "layout":
        with pytest.raises(ValueError, match="invalid BF16 row span layout"):
            _generated_qkv_request(tmp_path, replace(claim, spans=tuple(spans)))
    else:
        request = _generated_qkv_request(tmp_path, replace(claim, spans=tuple(spans)))
        with pytest.raises(ValueError, match="binding differs"):
            _certify_generated_qkv(request, np.ones((1, 64)))
        with pytest.raises(ValueError, match="already spent"):
            _certify_generated_qkv(request, np.ones((1, 64)))


@pytest.mark.parametrize("fault", ["changed_bias", "repinned_bias", "close"])
def test_generated_qkv_checks_bytes_and_confirmed_retirement_before_numeric_publication(
    tmp_path, monkeypatch, generated_qkv, fault,
):
    claim, _, path, bias_offset = generated_qkv
    if fault != "close":
        raw = bytearray(path.read_bytes())
        raw[bias_offset] ^= 1
        path.write_bytes(raw)
        if fault == "repinned_bias":
            with pytest.raises(ValueError, match="selected file differs"):
                _generated_qkv_request(tmp_path, replace(claim, shard_sha256=hashlib.sha256(raw).digest()))
            return

    def unexpected_certification(*_args):
        pytest.fail("unverified or unretired rows entered numeric certification")

    close = _AuthenticatedSourceFile.close

    def unconfirmed_close(owner):
        assert close(owner)
        return False

    monkeypatch.setattr(numeric, "certified_projection", unexpected_certification)
    request = _generated_qkv_request(tmp_path, claim)
    if fault == "close":
        monkeypatch.setattr(_AuthenticatedSourceFile, "close", unconfirmed_close)
        error, match = RuntimeError, "unconfirmed Safetensors descriptor retirement"
    else:
        error, match = RuntimeError, "whole SHA-256 mismatch"
    with pytest.raises(error, match=match):
        _certify_generated_qkv(request, np.ones((1, 64)))
    with pytest.raises(ValueError, match="already spent"):
        _certify_generated_qkv(request, np.ones((1, 64)))


@pytest.mark.parametrize("fault", ["replace_link", "replace_target", "retarget"])
def test_generated_qkv_withholds_staged_results_on_terminal_identity_change(
    tmp_path, monkeypatch, generated_qkv, fault,
):
    claim, _, logical, _ = generated_qkv
    target, alternate = tmp_path / "blob", tmp_path / "alternate"
    logical.rename(target)
    alternate.write_bytes(target.read_bytes())
    logical.symlink_to(target.name)
    request = _generated_qkv_request(tmp_path, claim)
    certify, round_words = numeric.certified_projection, numeric.q16_to_bf16_words
    retired, rounded, published = [], [], []
    close = _AuthenticatedSourceFile.close

    def record_close(owner):
        retired.append(close(owner))
        return retired[-1]

    def change_identity():
        assert retired == [True]
        if fault == "replace_target":
            alternate.replace(target)
        else:
            replacement = tmp_path / "replacement"
            replacement.symlink_to((target if fault == "replace_link" else alternate).name)
            replacement.replace(logical)

    def certify_then_retarget(*args, **kwargs):
        result = certify(*args, **kwargs)
        if fault == "retarget":
            change_identity()
        return result

    def round_then_change(values):
        result = round_words(values)
        rounded.append(tuple(result))
        if fault != "retarget":
            change_identity()
        return result

    monkeypatch.setattr(_AuthenticatedSourceFile, "close", record_close)
    monkeypatch.setattr(numeric, "certified_projection", certify_then_retarget)
    monkeypatch.setattr(numeric, "q16_to_bf16_words", round_then_change)
    with pytest.raises(ValueError, match="logical BF16 row shard identity changed"):
        published.append(_certify_generated_qkv(request, np.ones((1, 64))))
    assert retired == [True] and len(rounded) == 1 and not published
    with pytest.raises(ValueError, match="already spent"):
        _certify_generated_qkv(request, np.ones((1, 64)))


def test_generated_qkv_late_invalidation_wins_over_publication(tmp_path, monkeypatch, generated_qkv):
    claim, _, _, _ = generated_qkv
    request = _generated_qkv_request(tmp_path, claim)
    staged, resume = Event(), Event()
    round_words = numeric.q16_to_bf16_words
    inputs = np.ones((1, 64))

    def pause_after_rounding(values):
        result = round_words(values)
        staged.set()
        assert resume.wait(timeout=5)
        return result

    monkeypatch.setattr(numeric, "q16_to_bf16_words", pause_after_rounding)
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(_certify_generated_qkv, request, inputs)
        try:
            assert staged.wait(timeout=5)
            with pytest.raises(ValueError, match="already spent"):
                _certify_generated_qkv(request, inputs)
            request.invalidate()
        finally:
            resume.set()
        with pytest.raises(ValueError, match="generation is stale"):
            first.result(timeout=5)
    with pytest.raises(ValueError, match="already spent"):
        _certify_generated_qkv(request, inputs)
