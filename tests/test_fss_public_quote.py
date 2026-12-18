import pytest

from examples.benchmarks.client_light_width import SCHEDULES, config, encode
from pllm.runtime.fss_public_quote import (
    FssSourceError,
    compare_generated_checked_energy,
    compare_generated_kv_replay,
    describe_checked_energy_geometry,
    describe_generated_checked_energy,
)


def quote(width, input_rows, selections):
    return [
        describe_generated_checked_energy(
            encode(config(width)), input_rows=input_rows, selections=selections, schedule=schedule,
        )
        for schedule in SCHEDULES
    ]


def test_width_two_reproduces_existing_single_selection_send_census():
    baseline, parallel = quote(2, 1, 1)
    for arm, expected_sends, expected_norm, expected_pairs in (
        (baseline, 253, 204, 690),
        (parallel, 109, 60, 543),
    ):
        assert arm["extent"] == "complete"
        assert arm["first_material_refusal"] is None
        assert arm["material_wire_bytes"] is None
        census = arm["floor_transport"]
        groups = census["peer_frames_per_holder_by_operator"]
        assert census["peer_frames_per_holder"] == sum(groups.values()) == expected_sends
        assert groups["norm"] == expected_norm
        assert census["records_per_holder"] == arm["resources"]["primitive_requests_per_party"]
        material = census["fresh_material_bytes_both_holders_by_operator"]
        assert material.keys() == groups.keys()
        assert sum(material.values()) == census["fresh_material_bytes_both_holders"]
        assert sum(material.values()) == arm["resources"]["private_material_cumulative_bytes"]
        assert census["triple_pairs"] == expected_pairs
        assert census["triple_bytes_both_holders"] == 48 * expected_pairs
        keys = census["encoded_dcf_bytes_both_holders_by_operator"]
        triples = census["triple_bytes_both_holders_by_operator"]
        # One two-bit one-hot key and one u64 mask per holder.
        assert keys["embedding"] == 2 * (24 + 26 * 2)
        assert material["embedding"] - keys["embedding"] == 16
        assert triples["embedding"] == keys["validity_mask"] == 0
        assert triples["validity_mask"] == material["validity_mask"] == 48
        assert all(keys[k] + triples[k] <= material[k] for k in material)
        assert sum(keys.values()) == census["encoded_dcf_bytes_both_holders"]
        assert sum(triples.values()) == census["triple_bytes_both_holders"]
        assert sum(keys.values()) + sum(triples.values()) + census[
            "mask_and_auxiliary_bytes_both_holders"
        ] == sum(material.values())


def test_kv_estimate_keeps_full_attention_and_charges_batched_sends():
    result = compare_generated_kv_replay(encode(config(8)), input_rows=4, schedule="tensor-rms-v1")
    replay = result["prefix_replay"]["floor_transport"]
    estimate = result["resident_kv_full_attention_estimate"]
    for counter in (
        "fresh_material_bytes_both_holders", "encoded_dcf_bytes_both_holders",
        "triple_bytes_both_holders", "peer_frame_bytes_both_holders", "peer_frames_per_holder",
    ):
        groups = estimate[counter + "_by_operator"]
        assert sum(groups.values()) == estimate[counter] < replay[counter]
        for op in ("scores", "scale", "softmax", "values", "argmax", "validity_mask"):
            assert groups[op] == replay[counter + "_by_operator"][op]
    sends = estimate["peer_frames_per_holder_by_operator"]
    assert sends["embedding"] == 6
    assert sends["norm"] == 111 + 90
    assert sends["linear"] == 16
    assert sends["validity_mask"] == 1
    assert estimate["fresh_material_bytes_both_holders_by_operator"]["linear"] == 747_496 + 157_544


def test_single_layer_quote_limit_is_opt_in_and_rejects_multiple_layers():
    model = {**config(896, full=True), "num_hidden_layers": 1, "vocab_size": 3}
    with pytest.raises(FssSourceError, match="exceeds 32 MiB"):
        describe_generated_checked_energy(
            encode(model), input_rows=1, selections=1, schedule="tensor-rms-v1",
        )
    with pytest.raises(FssSourceError, match="exactly one layer"):
        compare_generated_kv_replay(
            encode({**config(8), "num_hidden_layers": 2}), input_rows=4, schedule="tensor-rms-v1",
        )
    with pytest.raises(FssSourceError, match="exceeds 128 MiB"):
        compare_generated_kv_replay(
            encode({**model, "vocab_size": 151936}), input_rows=4, schedule="tensor-rms-v1",
        )


def test_width_896_batch_splits_and_projected_norm_delta():
    one = quote(896, 1, 1)
    source = encode(config(896))
    two_layers = encode({**config(896), "num_hidden_layers": 2})
    full = encode(config(896, full=True))
    batch, [projected_two, projected_full] = compare_generated_checked_energy(
        source, input_rows=4, selections=2, projection_targets=(two_layers, full),
    )
    assert [arm["floor_transport"]["triple_pairs"] for arm in batch.values()] == [474_646, 473_176]
    for single_arm, batch_arm in zip(one, batch.values(), strict=True):
        assert single_arm["extent"] == batch_arm["extent"] == "complete"
        single_sends, batch_sends = [
            arm["floor_transport"]["peer_frames_per_holder_by_operator"]["norm"]
            for arm in (single_arm, batch_arm)
        ]
        # Ten padded body rows over two selections. For RMS sends the bounded
        # schedule gives up the cross-row batching seen at width two.
        assert batch_sends == 10 * single_sends
    assert projected_full == {
        "peer_sends_per_holder": -23_520,
        "peer_frame_bytes_both_holders": -5_934_880,
        "fresh_material_bytes_both_holders": -1_152_480,
        "packet_bytes_per_holder_bound": -3_457_440,
        "records_per_holder": -24_010,
    }
    control, [observed_two] = compare_generated_checked_energy(
        two_layers, input_rows=4, selections=2, projection_targets=(two_layers,),
    )
    assert [arm["floor_transport"]["triple_pairs"] for arm in control.values()] == [821_914, 819_464]
    assert projected_two == observed_two


def test_projection_rejects_mismatched_width():
    with pytest.raises(FssSourceError, match="matching width, padded rows and epsilon"):
        compare_generated_checked_energy(
            encode(config(2)), input_rows=4, selections=2, projection_targets=(encode(config(8)),),
        )


def test_full_qwen_config_admits_source_geometry_only():
    full = encode(config(896, full=True))
    geometry = describe_checked_energy_geometry(full, input_rows=4, selections=2)
    shapes = geometry["source_shapes"]
    assert len(shapes) == 290
    assert len(geometry["rotary_shapes"]) == 48
    assert shapes["model.embed_tokens.weight"] == [151936, 896]
    assert shapes["model.layers.23.mlp.gate_proj.weight"] == [4864, 896]
    assert geometry["rms_sites_per_selection"] == 49
    assert geometry["source_q12_value_bytes"] == 3_952_262_144
    for schedule in SCHEDULES:
        with pytest.raises(FssSourceError, match="exceeds 32 MiB"):
            describe_generated_checked_energy(full, input_rows=4, selections=2, schedule=schedule)
