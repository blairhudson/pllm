"""Exercise the real encrypted reduction and fail-closed ROSETTA boundary."""
from unittest.mock import Mock

import pytest

from examples.benchmarks import qwen_rosetta_denominator
from pllm.runtime import bfv_lookup
from pllm.runtime.rosetta_conversion import DenominatorConversionUnavailable


@pytest.mark.he
def test_rosetta_dyadic_denominator_refuses_live_switch_before_selector_setup(monkeypatch):
    seal = pytest.importorskip("_sealapi_cpp")
    key_generator = Mock(wraps=seal.KeyGenerator)
    monkeypatch.setattr(seal, "KeyGenerator", key_generator)
    fallback = Mock(side_effect=AssertionError("BFV lookup cannot receive a live CKKS denominator"))
    monkeypatch.setattr(bfv_lookup, "affine_reciprocals", fallback)

    gate = qwen_rosetta_denominator.require_live_denominator_conversion

    def check_encrypted_input(arithmetic, denominator, *, source_slot):
        assert isinstance(denominator, seal.Ciphertext)
        assert denominator.size() == 2
        assert dict(arithmetic.counts) == {"rotations": 3, "ciphertext_additions": 3}
        with pytest.raises(DenominatorConversionUnavailable) as refused:
            gate(arithmetic, denominator, source_slot=source_slot)
        raise refused.value

    conversion = Mock(side_effect=check_encrypted_input)
    monkeypatch.setattr(qwen_rosetta_denominator, "require_live_denominator_conversion", conversion)
    report = qwen_rosetta_denominator.benchmark()

    conversion.assert_called_once()
    key_generator.assert_called_once()  # CKKS source setup only.
    fallback.assert_not_called()
    assert report["conversion"]["refusal"] == "rosetta-denominator-conversion-unavailable"
    assert report["conversion"]["source_slot"] == 0
    assert report["causal_prefix"] == 4 and report["head_width"] == 64
    assert report["expected_denominator"] == sum(report["weight_numerators"]) / 4096
    assert report["checked_slots"] == 4096
    assert report["max_abs_error"] <= report["abs_tolerance"] == 1e-5
    assert report["terminal_decryptions"] == 1
    assert report["rotation_keys"] == (1,)
    assert report["ckks_state"]["input"] == report["ckks_state"]["output"] == {
        "remaining_levels": 1, "scale": float(2**40),
    }
    assert set(report["setup_frame_bytes"]) == {"parameters", "public-key", "galois-keys"}
    assert report["request_bytes"] == report["reply_bytes"] > 0
