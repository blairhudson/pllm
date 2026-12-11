from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import pytest

from run_pinned_quote import _reviewed_tensors
from semantic_plan_reference import (
    CONFIG_SCHEMA, CONFIG_SHA256, PLAN_SCHEMA, PLAN_SHA256, canonical_stream,
    normalized_config, pinned_config_bytes, pinned_semantic_plan, semantic_plan,
)
from semantic_reference import blueprint


def test_frozen_semantic_plan_wire_pins():
    config = normalized_config()
    assert config["rms_norm_eps"] == "1e-6"
    assert "sliding_window" not in config and "use_sliding_window" not in config
    assert sha256(canonical_stream(CONFIG_SCHEMA, config)).hexdigest() == CONFIG_SHA256
    plan = semantic_plan()
    assert plan["config_digest"] == CONFIG_SHA256
    wire = canonical_stream(PLAN_SCHEMA, plan)
    assert wire.startswith(b'pllm.decoder_plan.v1\0{"adapter":"pllm.qwen2.v1",')
    assert sha256(wire).hexdigest() == PLAN_SHA256
    assert canonical_stream(PLAN_SCHEMA, dict(reversed(list(plan.items())))) == wire


def test_both_phase_schedules_and_typed_state():
    plan = semantic_plan()
    prefill, decode = plan["prefill"], plan["decode"]
    assert prefill["query_sequence"] == decode["query_sequence"] == 1
    assert (prefill["maximum_key_sequence"], decode["maximum_key_sequence"]) == (1, 2)
    assert prefill["state_inputs"] == []
    assert prefill["state_outputs"] == decode["state_outputs"]
    expected = [id_ for id_, _ in blueprint({"family": "qwen2", "dimensions": {"layers": 1}})]
    for phase in (prefill, decode):
        ops = phase["operations"]
        by_id = {op["id"]: op for op in ops}
        assert [op["id"] for op in ops] == expected
        seen = {"input.tokens", "input.positions", "input.attention_mask", "input.sequence_lengths"}
        seen.update(state["id"] for state in phase["state_inputs"])
        for op in ops:
            assert set(op["inputs"]) <= seen
            assert op["id"] not in seen
            seen.add(op["id"])
        for kind, state_in, state_out in zip(
            ("key", "value"), decode["state_inputs"], phase["state_outputs"], strict=True,
        ):
            expected_state = {"kind": kind, "layer": 0, "shape": [1, 1, 2, 2],
                              "maximum_sequence": 2}
            assert state_in == {"id": f"state.layer.0.{kind}", **expected_state}
            assert state_out == {"id": f"layer.0.{kind}_append", **expected_state}
            append = by_id[state_out["id"]]
            assert append["state_kind"] == kind
            assert append["attributes"]["mode"] == ("append" if phase is decode else "initialize")
            assert (state_in["id"] in append["inputs"]) == (phase is decode)
            assert by_id[f"layer.0.{kind}_view"]["output_shape"] == [
                1, 1, phase["maximum_key_sequence"], 2,
            ]


def test_digest_binds_schedule_state_and_feedback():
    plan = semantic_plan()
    assert plan["token_feedback"] is True
    for graph in (plan["prefill"], plan["decode"]):
        head, selection, feedback = graph["operations"][-3:]
        assert selection["inputs"] == [head["id"]]
        assert selection["operator"] == "greedy_token_selection"
        assert feedback["inputs"] == [selection["id"]]
        assert graph["output"] == feedback["id"] == "token_feedback"

    reordered = deepcopy(plan)
    ops = reordered["prefill"]["operations"]
    ops[2], ops[3] = ops[3], ops[2]  # Independent projections; order still matters on wire.

    retyped = deepcopy(plan)
    retyped["decode"]["state_inputs"][0]["kind"] = "value"

    rewired = deepcopy(plan)
    rewired["decode"]["operations"][-1]["inputs"] = ["input.tokens"]

    for variant in (reordered, retyped, rewired, {**plan, "token_feedback": False}):
        assert sha256(canonical_stream(PLAN_SCHEMA, variant)).hexdigest() != PLAN_SHA256


PINNED_CONFIG = "c3f15d3ec0180623ac2f54236c022490dd79bc6a00b5fbc4a1ffd038a43f7668"
PINNED_PLAN = "9789aca4a6a9f8623ad463f4ecf63a1608feb8c71ce1b830563566784dccd19a"


@pytest.fixture
def pinned_metadata():
    fixture = Path(__file__).resolve().parents[5] / "tests/fixtures/qwen25_0_5b_config.json"
    config = pinned_config_bytes(fixture.read_bytes())
    # Existing reviewed tensor contract reconstructs the pinned review bytes.
    # Tests do not need the ignored local attestation file.
    rows = [[name, shape, dtype] for name, (shape, _, dtype) in sorted(_reviewed_tensors().items())]
    return config, json.dumps(rows, separators=(",", ":")).encode()


def test_pinned_full_width_semantic_plan(pinned_metadata):
    plan = pinned_semantic_plan(*pinned_metadata)
    assert plan["config_digest"] == PINNED_CONFIG
    assert sha256(canonical_stream(PLAN_SCHEMA, plan)).hexdigest() == PINNED_PLAN
    expected = [name for name, _ in blueprint({"family": "qwen2", "dimensions": {"layers": 24}})]
    for mode, keys in (("prefill", 1), ("decode", 2)):
        phase = plan[mode]
        assert [op["id"] for op in phase["operations"]] == expected
        assert phase["maximum_key_sequence"] == keys
        assert len(phase["state_outputs"]) == 48
        assert len(phase["state_inputs"]) == (48 if mode == "decode" else 0)
        ops = {op["id"]: op for op in phase["operations"]}
        for layer in range(24):
            prefix = f"layer.{layer}."
            assert ops[prefix + "q_heads"]["output_shape"] == [1, 14, 1, 64]
            assert ops[prefix + "key_view"]["output_shape"] == [1, 2, keys, 64]
            assert ops[prefix + "attention_scores"]["attributes"] == {"group_size": 7}
            assert ops[prefix + "gate_proj"]["output_shape"] == [1, 1, 4864]
            assert ops[prefix + "rope_k"]["attributes"]["theta"] == 1_000_000
            prev = f"layer.{layer - 1}.mlp_residual" if layer else "token_lookup"
            assert ops[prefix + "input_norm"]["inputs"] == [prev]
            for offset, kind in enumerate(("key", "value")):
                state = phase["state_outputs"][2 * layer + offset]
                assert state == {"id": prefix + kind + "_append", "kind": kind, "layer": layer,
                                 "shape": [1, 2, 2, 64], "maximum_sequence": 2}
        assert ops["output_head"]["output_shape"] == [1, 151936]
        assert ops["output_head"]["attributes"]["tied"] is True
        assert ops["token_feedback"]["inputs"] == ["token_selection"]


def test_pinned_metadata_and_plan_reject_substitutions(pinned_metadata):
    config, storage = pinned_metadata
    with pytest.raises(ValueError, match="config pin"):
        pinned_semantic_plan(config.replace(b"1e-06", b"1e-6"), storage)
    with pytest.raises(ValueError, match="storage pin"):
        pinned_semantic_plan(config, storage.replace(b'"BF16"', b'"F16"', 1))

    plan = pinned_semantic_plan(config, storage)
    plan["decode"]["state_inputs"][-1]["kind"] = "key"
    assert sha256(canonical_stream(PLAN_SCHEMA, plan)).hexdigest() != PINNED_PLAN
