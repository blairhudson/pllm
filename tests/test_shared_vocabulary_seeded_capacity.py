from dataclasses import replace

import numpy as np
import pytest

import test_shared_vocabulary_norm_tail as local_delivery

from pllm.metrics.shared_graph_scale_probe import vocabulary_graph_scale_fixture
from pllm.metrics.shared_layer_probe import _ring_words
from pllm.metrics.shared_vocabulary_cycle_probe import _issue_wide_packets
from pllm.metrics.shared_vocabulary_probe import _feedback_oracle
from pllm.runtime.shared_graph_scale import quote_vocabulary_graph_scale
from pllm.runtime.shared_mpc import SharedMPCError
from pllm.runtime.shared_vocabulary_boolean import boolean_vocabulary_plan
from pllm.runtime.shared_vocabulary_capacity import capacity_vocabulary_plan
from pllm.runtime.shared_vocabulary_decoder import fused_vocabulary_plan, interval_vocabulary_plan
from pllm.runtime.shared_vocabulary_decoder_fusion import boolean_short_floor_vocabulary_plan, transform
from pllm.runtime.shared_vocabulary_long import prefix_bound_vocabulary_plan, validate_long_vocabulary_plan
from pllm.runtime.shared_vocabulary_width import width_vocabulary_plan


def _plans(decisions, *, boolean_levels=8):
    original, prompt = vocabulary_graph_scale_fixture(
        width=16, decisions=decisions, candidates=256, single_opening=True,
    )
    plan = fused_vocabulary_plan(prefix_bound_vocabulary_plan(original), validate=False)
    plan = replace(
        plan, precompute_embeddings=True,
        vocabulary=replace(
            plan.vocabulary, compressed_moves=True, split_selector_levels=8, packed_split_two_exchange=True,
        ),
    )
    plan = interval_vocabulary_plan(width_vocabulary_plan(plan, batch_folded_gates=True, validate=False), validate=False)
    plan = capacity_vocabulary_plan(
        plan, compact_splits=True, packed_values=True, indexed_probability=True, boolean_layers=(0, 1),
        seeded_carry_scores=True, validate=False,
    )
    return original, boolean_vocabulary_plan(plan, levels=boolean_levels), prompt


def _combined_plan(plan):
    layers = tuple(
        replace(layer, attention=replace(layer.attention, contracted_products=True))
        for layer in plan.layers
    )
    return boolean_short_floor_vocabulary_plan(replace(plan, layers=layers, packed_indexed_keys=True))


def test_seeded_carry_composes_at_original_64_horizon_with_unchanged_limits():
    original, plan, _ = _plans(64)
    assert original.decisions == plan.decisions == 64
    assert original.vocabulary.candidates == plan.vocabulary.candidates == 256
    np.testing.assert_array_equal(plan.head_weight, original.head_weight)
    np.testing.assert_array_equal(plan.vocabulary.embeddings, original.vocabulary.embeddings)
    for operation in (fused_vocabulary_plan, interval_vocabulary_plan, width_vocabulary_plan, capacity_vocabulary_plan):
        with pytest.raises(SharedMPCError, match="must be boolean"):
            operation(plan, validate=1)
    quote = quote_vocabulary_graph_scale(plan, dense_split_tables=True, dense_short_tables=True)
    assert quote["status"] == "refused"
    total = quote["minimum_key"]["total"]
    assert (total["floor_elements"], total["key_bytes"], total["body_bytes"]) == (24_057, 2_295_491, 9_832_043)
    with pytest.raises(SharedMPCError, match="exceeds admission: floor_elements, key_bytes, body_bytes"):
        validate_long_vocabulary_plan(plan, admit=True, dense_split_tables=True, dense_short_tables=True)


@pytest.mark.asyncio
async def test_seeded_carry_packet_delivery_preserves_token_embedding_and_resident_kv():
    original, plan, prompt = _plans(44)
    plan = transform(plan, norm_layers=(0,))
    quote = validate_long_vocabulary_plan(plan, admit=True)
    assert quote["status"] == "quoted"
    total = quote["allocated"]["total"]
    assert total["floor_elements"] == 16_197
    assert all(total[name] <= limit for name, limit in quote["limits"].items())
    assert quote["seeded_score_material_per_party"] == {
        "wire_body_bytes": 215_166,
        "retained_bytes": 215_166,
        "shake_output_bytes": 614_958,
        "expanded_array_bytes": 2_593_158,
        "peak_slot_expanded_array_bytes": 69_168,
    }
    await local_delivery._execute_local(plan, prompt, tuple(_feedback_oracle(original, prompt)))


@pytest.mark.asyncio
async def test_combined_64_decision_plan_passes_full_admission_and_local_parity(monkeypatch):
    original, plan, prompt = _plans(64, boolean_levels=4)
    plan = boolean_short_floor_vocabulary_plan(_combined_plan(plan), norm_weight_sites=((0, "post"),))
    options = dict(dense_split_tables=True, dense_short_tables=True, step_exchange_target=134)
    quote = validate_long_vocabulary_plan(plan, admit=True, **options)
    assert quote["status"] == "quoted"
    total = quote["allocated"]["total"]
    assert (total["floor_elements"], total["key_bytes"], total["body_bytes"]) == (15_257, 2_022_596, 5_523_124)
    assert all(total[name] <= limit for name, limit in quote["limits"].items())
    assert quote["lookup_evaluate_hmacs_per_party"] < 8_000_000
    np.testing.assert_array_equal(plan.head_weight, original.head_weight)
    np.testing.assert_array_equal(plan.vocabulary.embeddings, original.vocabulary.embeddings)

    def issue(digest, schedule, **packed_split_options):
        admission, packets, steps = _issue_wide_packets(digest, schedule, **packed_split_options, **options)
        observed = {
            "floor_elements": sum(step["material_per_party"]["masks"] for step in steps),
            "key_bytes": sum(step["material_per_party"]["key_bytes"] for step in steps),
            "body_bytes": sum(step["material_per_party"]["body_bytes"] for step in steps),
            "ring_words": sum(_ring_words(step["material_per_party"]) for step in steps),
            "exchanges": sum(step["dependent_duplex_rounds"] for step in steps),
        }
        if observed != {name: total[name] for name in observed}:
            for packet in packets:
                packet.cancel()
            pytest.fail(f"dealer issuance diverges from the final quote: {observed}")
        return admission, packets, steps

    monkeypatch.setattr(local_delivery, "_issue_wide_packets", issue)
    await local_delivery._execute_local(plan, prompt, tuple(_feedback_oracle(original, prompt)))
