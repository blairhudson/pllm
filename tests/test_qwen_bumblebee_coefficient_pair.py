import importlib.util
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from examples.benchmarks import qwen_bumblebee_coefficient_pair as pair
from pllm.runtime.framing import decode_frame, encode_frame


requires_he = pytest.mark.skipif(importlib.util.find_spec("tenseal") is None, reason="TenSEAL unavailable")


@pytest.mark.he
@requires_he
def test_live_generated_rotary_pair():
    report = pair.benchmark()
    assert report["execution"].startswith("live local keyless provider")
    assert report["layout"]["input_shape"] == [1, 896]
    assert report["layout"]["positions"] == [4]
    assert report["layout"]["head_dim"] == 64
    assert report["layout"]["pair"] == [7, 39]
    assert report["dot_addresses_before_pack"] == [[0, 895], [1, 895]]
    assert report["dot_addresses_after_pack"] == [(0, 0), (0, 1)]
    assert report["automorphisms"] == 23
    assert report["masked_coefficients"] == 4096
    assert report["masked_reply_noise_bits"] > 0
    assert report["rotation_fraction_bits"] == 8
    assert report["exact_terminal_codes"] == [-859018, 1259405]
    assert max(map(abs, report["exact_terminal_codes"])) <= report["public_signed_pair_bound"] < pair.MODULUS // 2
    traffic = report["traffic"]
    assert traffic["total_application_bytes"] == sum(traffic[key] for key in (
        "client_to_provider_setup_bytes", "client_to_provider_query_bytes",
        "provider_to_client_masked_reply_bytes", "provider_to_terminal_rotated_share_bytes",
    ))


@pytest.mark.parametrize("change", [
    {"positions": [5]}, {"positions": [4.0]}, {"input_shape": [1, 895]},
    {"pair": [7, 38]}, {"pair": [39, 7]}, {"pair": [7]},
    {"shape": [1, 1, 1, True]}, {"coefficient_indices": [0, True]},
])
def test_bad_pair_metadata_refused_before_seal_load(monkeypatch, change):
    load = Mock()
    monkeypatch.setattr(pair, "load_frame", load)
    ciphertext = bytes(pair.CIPHERTEXT_BYTES)
    request = encode_frame(pair._header("coefficient_query") | change, ciphertext)
    reply = encode_frame(pair._header("masked_coefficient_reply") | change, ciphertext)

    with pytest.raises(ValueError, match="position, extent or pair"):
        pair._evaluate_request(request, None, None, None, None, None, None, None)
    with pytest.raises(ValueError, match="position, extent or pair"):
        pair._decrypt_and_rotate(reply, None, None, None, None, None)

    load.assert_not_called()


def test_provider_masks_every_coefficient_before_serializing(monkeypatch, tmp_path):
    seal, context, query, packed = Mock(), Mock(), Mock(), Mock()
    query.size.return_value = 2
    query.is_ntt_form.return_value = False
    query.parms_id.return_value = context.first_parms_id.return_value
    seal.Plaintext.side_effect = str
    monkeypatch.setattr(pair, "load_frame", Mock(return_value=query))
    monkeypatch.setattr(
        pair.packing, "pack_lwes", Mock(return_value=(packed, pair.PACKED_ADDRESSES, pair.AUTOMORPHISMS)),
    )
    mask = list(range(1, pair.DEGREE + 1))
    random = Mock(side_effect=mask)
    monkeypatch.setattr(pair.secrets, "randbelow", random)
    evaluator = seal.Evaluator.return_value

    def save(ciphertext, path, size):
        assert ciphertext is packed
        expected_mask = " + ".join(
            [f"{value:X}x^{value - 1}" for value in reversed(mask[1:])] + ["1"],
        )
        evaluator.sub_plain_inplace.assert_called_once_with(packed, expected_mask)
        return bytes(size)

    monkeypatch.setattr(pair, "save_frame", save)
    request = encode_frame(pair._header("coefficient_query"), bytes(pair.CIPHERTEXT_BYTES))
    rotation = np.ones((1, 2), dtype=np.int64), np.zeros((1, 2), dtype=np.int64), [1, 0]
    _, share = pair._evaluate_request(request, seal, None, context, None, tmp_path, [[1], [2]], rotation)

    assert random.call_count == pair.DEGREE
    np.testing.assert_array_equal(np.frombuffer(decode_frame(share).payload, dtype="<u4"), mask[:2])


@pytest.mark.parametrize("payload, error", [
    (bytes(4), "position, extent or pair"),
    (np.array([0, pair.MODULUS], dtype="<u4").tobytes(), "invalid rotated coefficient pair"),
])
def test_terminal_rejects_malformed_pair(payload, error):
    frame = encode_frame(pair._header("rotated_provider_pair"), payload)
    with pytest.raises(ValueError, match=error):
        pair._terminal_codes(np.zeros((1, 2), dtype=np.int64), frame)


@pytest.mark.he
@requires_he
def test_late_wrong_position_publishes_no_report(monkeypatch, tmp_path, capfd):
    terminal = pair._terminal_codes
    oracle = Mock()

    def corrupt_position(client_share, provider_frame):
        frame = decode_frame(provider_frame)
        frame.header["positions"] = [5]
        return terminal(client_share, encode_frame(frame.header, frame.payload))

    output = tmp_path / "report.json"
    monkeypatch.setattr(sys, "argv", ["qwen_bumblebee_coefficient_pair", "--output", str(output)])
    monkeypatch.setattr(pair, "_terminal_codes", corrupt_position)
    monkeypatch.setattr(pair, "_check_codes", oracle)

    with pytest.raises(ValueError, match="position, extent or pair"):
        pair.main()

    oracle.assert_not_called()
    assert not output.exists()
    assert capfd.readouterr().out == ""
