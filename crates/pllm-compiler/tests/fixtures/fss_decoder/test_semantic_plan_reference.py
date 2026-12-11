from copy import deepcopy
from hashlib import sha256

from semantic_plan_reference import (
    CONFIG_SCHEMA, CONFIG_SHA256, PLAN_SCHEMA, PLAN_SHA256, canonical_stream,
    normalized_config, semantic_plan,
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
