import pytest

from examples.benchmarks.client_light_width import SCHEDULES, config, encode
from pllm.runtime.fss_public_quote import (
    FssSourceError,
    compare_generated_checked_energy,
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
