import numpy as np
import pytest

from benchmarks.research.activation_residual_compression import (
    BITS,
    HEADER,
    MAGIC,
    WIDTH,
    anchor_state,
    decode,
    encode,
    hadamard,
    protected_frames,
    public_cohorts,
    run,
)
from pllm.runtime.quantization import quantize_activation_per_row
from pllm.runtime.stage_protocol import PreparedStageBatchRequest, ProtocolError


@pytest.mark.parametrize("bits", BITS)
def test_plain_packet_round_trip_uses_repo_quantizer_and_exact_local_sizes(bits):
    # Odd element count exercises partial-byte packing for sub-byte widths.
    rows = np.array([[1, 2, -3], [0, -8, 6], [0, 0, 0]], dtype=np.float32)
    packet = encode(rows, bits, "plain", b"")
    quantized = quantize_activation_per_row(rows, bits=bits)
    np.testing.assert_array_equal(
        decode(packet, b""),
        quantized.values * quantized.scales[:, None],
    )
    assert len(packet) == HEADER.size + 4 * len(rows) + (rows.size * bits + 7) // 8
    assert len(packet) == len(encode(rows * 12, bits, "plain", b""))


def test_rotation_is_self_inverse_and_constant_anchor_reconstructs_exactly():
    basis = np.eye(WIDTH, dtype=np.float32)
    rotated = hadamard(basis)
    np.testing.assert_array_equal(rotated @ rotated.T, basis)
    np.testing.assert_array_equal(hadamard(rotated), basis)
    rows = np.arange(WIDTH, dtype=np.float32)[None, :].repeat(2, axis=0)
    state = anchor_state(rows)
    assert len(state) == 4 * WIDTH
    packet = encode(rows, 4, "anchor_rotation", state)
    np.testing.assert_array_equal(decode(packet, state), rows)
    with pytest.raises(ValueError, match="anchor state"):
        decode(packet, b"")


def test_local_packet_rejects_malformed_metadata_and_reserved_codes():
    packet = encode(np.ones((1, 1), dtype=np.float32), 3, "plain", b"")
    with pytest.raises(ValueError, match="packet length"):
        decode(packet[:-1], b"")
    with pytest.raises(ValueError, match="padding"):
        decode(packet[:-1] + b"\x86", b"")
    with pytest.raises(ValueError, match="reserved"):
        decode(packet[:-1] + b"\x07", b"")
    header = HEADER.pack(MAGIC, 1, 1, 3, 0)
    with pytest.raises(ValueError, match="scales"):
        decode(header + np.array([np.nan], dtype="<f4").tobytes() + packet[-1:], b"")


def test_fixed_width_prepared_transport_cannot_substitute_the_local_packet():
    rows = np.zeros((6, WIDTH), dtype=np.float32)
    packet = encode(rows, 4, "plain", b"")
    same_geometry = np.arange(rows.size, dtype=np.float32).reshape(rows.shape)
    original = protected_frames(rows)
    assert protected_frames(same_geometry) == original
    assert original == {
        "rows": 6,
        "input_features": 64,
        "output_features": 32,
        "ring_wire_bits": 24,
        "stage_packed_bits": 20,
        "full_ring_upload_bytes": 1286,
        "full_ring_reply_bytes": 613,
        "stage_packed_upload_bytes": 1095,
        "stage_packed_reply_bytes": 571,
    }
    with pytest.raises(ProtocolError, match="encoded payload"):
        PreparedStageBatchRequest.pack_encoded(
            "01" * 16,
            tuple(f"{index:032x}" for index in range(6)),
            packet,
            *rows.shape,
            original["ring_wire_bits"],
        )


def test_report_compares_heldout_payload_error_and_charges_cold_state():
    report = run()
    public, digest = public_cohorts()
    assert not report["selectable"]
    assert report["protected_frame_savings_bytes"] == 0
    assert report["fixture_sha256"] == digest
    assert report["cohorts"]["public_heldout"]["calibration_rows"] == len(public["tuning"])
    assert report["cohorts"]["public_confirmation"]["heldout_rows"] == len(public["confirmation"])
    for cohort in report["cohorts"].values():
        for mode, comparisons in cohort["comparisons"].items():
            for result in comparisons:
                candidate = result["candidate"]
                matches = result["plain_matches"]
                state = 0 if mode == "rotation" else 4 * WIDTH
                assert candidate["client_decoder_state_bytes"] == state
                assert candidate["local_cold_bytes"] == candidate["local_warm_bytes"] + state
                assert (
                    matches["equal_warm_payload"]["local_warm_bytes"]
                    == candidate["local_warm_bytes"]
                )
                assert (
                    matches["best_within_cold_budget"]["local_cold_bytes"]
                    <= candidate["local_cold_bytes"]
                )
                for metric in ("relative_l2", "max_abs_error"):
                    match = matches[f"smallest_at_{metric}"]
                    if match is not None:
                        assert match[metric] <= candidate[metric]
                        assert all(
                            point[metric] > candidate[metric]
                            for point in cohort["plain_ladder"]
                            if point["local_warm_bytes"] < match["local_warm_bytes"]
                        )
                assert result["reconstructed_prepared_frames"] == cohort["baseline_prepared_frames"]
    stationary = report["cohorts"]["synthetic_stationary"]["comparisons"]["anchor_rotation"][0]
    assert (
        stationary["candidate"]["relative_l2"]
        < stationary["plain_matches"]["equal_warm_payload"]["relative_l2"]
    )
    shifted = report["cohorts"]["synthetic_anchor_shift"]["comparisons"]["anchor_rotation"][0]
    assert (
        shifted["candidate"]["relative_l2"]
        > shifted["plain_matches"]["equal_warm_payload"]["relative_l2"]
    )
