"""Independent tiny selected-decoder input adapter; ordinary correctness golden.

Arithmetic belongs to unchanged semantic_reference/oracle. No native outputs,
model lowering, or application imports. Writes only tiny-selected-expected.json.
"""
import math
import struct
import sys

from oracle import DENSE_PROFILE, GRAPH, HERE, canonical, checked, fields
from semantic_reference import blueprint, run_semantic

MAX_BYTES = 68 * 512 + 17 * 1024 + 2 * 1024 + 4096
assert MAX_BYTES == 58368


def f32_word(value):
    return struct.pack(">f", value).hex()


def tensor(shape, codes):
    assert math.prod(shape) == len(codes) <= 6
    return {"dtype": "f32", "shape": shape,
            "words": [f32_word(value / 4096) for value in codes]}


def inputs():
    # Independently authored from tests.rs tiny source formulas, not observations.
    tensors = {
        "embedding": tensor([3, 2], [((r * 7 + c * 5) % 17 - 8) * 256
                                    for r in range(3) for c in range(2)]),
        "layer.0.norm1.gamma": tensor([2], [4096, 4160]),
        "layer.0.norm2.gamma": tensor([2], [4032, 4096]),
        "final.gamma": tensor([2], [4160, 4032]),
    }
    bindings = [
        ["model.embed_tokens.weight", "embedding", [3, 2]],
        ["model.layers.0.input_layernorm.weight", "layer.0.norm1.gamma", [2]],
        ["model.layers.0.post_attention_layernorm.weight", "layer.0.norm2.gamma", [2]],
        ["model.norm.weight", "final.gamma", [2]],
    ]
    for role, native, kind, offset in (
        ("q", "self_attn.q_proj", 0, 0), ("k", "self_attn.k_proj", 0, 2),
        ("v", "self_attn.v_proj", 0, 4), ("o", "self_attn.o_proj", 1, 0),
        ("gate", "mlp.gate_proj", 4, 0), ("up", "mlp.up_proj", 2, 0),
        ("down", "mlp.down_proj", 3, 0),
    ):
        name = f"layer.0.{role}.weight"
        tensors[name] = tensor([2, 2], [((r * 7 + c * 3 + kind * 5) % 11 - 5) * 64
                                       for r in range(offset, offset + 2) for c in range(2)])
        bindings.append([f"model.layers.0.{native}.weight", name, [2, 2]])
        if role in ("q", "k", "v"):
            name = f"layer.0.{role}.bias"
            tensors[name] = tensor([2], [((r + kind) % 5 - 2) * 32
                                       for r in range(offset, offset + 2)])
            bindings.append([f"model.layers.0.{native}.bias", name, [2]])
    # Validator requires prefix+outputs capacity 3; native uses only rows 0,1.
    supplement = {"label": "oracle-capacity-supplement", "row": 2,
                  "cos_words": [f32_word(math.cos(2.0))] * 2,
                  "sin_words": [f32_word(math.sin(2.0))] * 2}
    for role, first in (("cos", ["3f800000", "3f800000", "3f0a5140", "3f0a5140"]),
                        ("sin", ["00000000", "00000000", "3f576aa4", "3f576aa4"])):
        tensors[f"rope.{role}"] = {"dtype": "f32", "shape": [3, 2],
                                   "words": first + supplement[f"{role}_words"]}
    bindings += [[f"layer.0.rope_{role}", "rope", [2, 2]] for role in ("q", "k")]
    c = {"id": "tiny-selected-token1", "family": "qwen2", "profile": DENSE_PROFILE,
         "graph_status": GRAPH,
         "dimensions": {"hidden": 2, "intermediate": 2, "layers": 1, "heads": 1,
                        "kv_heads": 1, "head_dim": 2, "vocab": 3, "max_positions": 3},
         "prefix": [1], "generation_count": 2, "eos_id": 2, "tied_head": True,
         # Derived coefficient: never claimed as appended native source IEEE.
         "attention_scale": {"dtype": "f32", "shape": [1],
                             "words": [f32_word(1.0 / math.sqrt(2))]},
         "norm_contract": "d13-rms-sumsq-plus-one",
         "rope_contract": "d13-split-half-per-product-floor", "tensors": tensors}
    assert len(tensors) == 16
    assert len(bindings) == len({b[0] for b in bindings}) == 16
    # Four rotary lanes, fourteen weights: 18 encoding uses, 62 actual words.
    assert sum(math.prod(b[2]) * (2 if b[1] == "rope" else 1) for b in bindings) == 62
    assert sum((math.prod(b[2]) + 2) // 3 if b[1] != "rope" else 1 for b in bindings) == 24
    return c, bindings, supplement


def graph(c):
    """Prescribe full-prefix graph operands; never read native graph/output."""
    p = "layer.0."
    specs = {
        "token_lookup": (["input.tokens"], [1, 1, 2], {}),
        p + "input_norm": (["token_lookup"], [1, 1, 2], {}),
    }

    def add(name, operands, shape, attributes=None):
        specs[p + name] = ([p + x for x in operands], shape, attributes or {})

    for role in ("q", "k", "v"):
        add(role + "_linear", ["input_norm"], [1, 1, 2])
        add(role + "_heads", [role + "_linear"], [1, 1, 1, 2])
    for role in ("q", "k"):
        add("rope_" + role, [role + "_heads"], [1, 1, 1, 2])
        specs[p + "rope_" + role][0].append("input.positions")
    for role, source in (("key", "rope_k"), ("value", "v_heads")):
        add(role + "_append", [source], [1, 1, 2, 2])
        specs[p + role + "_append"][0].extend([
            "input.positions", "input.attention_mask", "input.sequence_lengths"])
        add(role + "_view", [role + "_append"], [1, 1, 1, 2])
    add("attention_scores", ["rope_q", "key_view"], [1, 1, 1, 1], {"group_size": 1})
    add("attention_scale", ["attention_scores"], [1, 1, 1, 1], {"head_dim": 2})
    add("causal_mask", ["attention_scale"], [1, 1, 1, 1])
    specs[p + "causal_mask"][0].append("input.positions")
    add("softmax", ["causal_mask"], [1, 1, 1, 1], {"axis": -1})
    add("attention_values", ["softmax", "value_view"], [1, 1, 1, 2], {"group_size": 1})
    add("attention_hidden", ["attention_values"], [1, 1, 2])
    add("o_proj", ["attention_hidden"], [1, 1, 2])
    specs[p + "attention_residual"] = (["token_lookup", p + "o_proj"], [1, 1, 2], {})
    add("post_norm", ["attention_residual"], [1, 1, 2])
    add("gate_proj", ["post_norm"], [1, 1, 2])
    add("up_proj", ["post_norm"], [1, 1, 2])
    add("silu", ["gate_proj"], [1, 1, 2])
    add("gated_multiply", ["silu", "up_proj"], [1, 1, 2])
    add("down_proj", ["gated_multiply"], [1, 1, 2])
    add("mlp_residual", ["attention_residual", "down_proj"], [1, 1, 2])
    specs.update({
        "final_norm": ([p + "mlp_residual"], [1, 1, 2], {}),
        "last_hidden": (["final_norm", "input.sequence_lengths"], [1, 2], {}),
        "output_head": (["last_hidden"], [1, 3], {}),
        "token_selection": (["output_head"], [1], {}),
        "token_feedback": (["token_selection"], [1, 1], {}),
    })
    order = blueprint(c)
    assert len(order) == len(specs) == 34
    return {"fixture_id": c["id"], "operators": [
        {"semantic_index": index, "id": id_, "operator": kind,
         "inputs": specs[id_][0], "declared_shape": specs[id_][1], "attributes": specs[id_][2]}
        for index, (id_, kind) in enumerate(order)]}


def bounded(result):
    """Fixture-only serialized-input limits, not parser heap or NativeBudget."""
    fields(result, "schema fixture_id profile input_sha256 semantic_graph_sha256 source_encodings nodes states final adapter")
    assert len(result["nodes"]) == 68
    assert len(result["source_encodings"]) == 17
    assert len(result["states"]) == 2
    for index, node in enumerate(result["nodes"]):
        fields(node, "selection semantic_index id shape fractional values")
        assert (node["selection"], node["semantic_index"]) == divmod(index, 34)
        assert len(node["id"]) <= 26
        assert len(node["shape"]) <= 4 and math.prod(node["shape"]) == len(node["values"]) <= 4
        assert len(canonical(node)) <= 512
    for source in result["source_encodings"]:
        fields(source, "name dtype shape ieee_words q12_values")
        assert len(source["shape"]) <= 2
        assert math.prod(source["shape"]) == len(source["ieee_words"]) == len(source["q12_values"]) <= 6
        assert all(len(word) == 8 for word in source["ieee_words"])
        assert len(canonical(source)) <= 1024
    for state in result["states"]:
        fields(state, "selection active_prefix_ids_private input_token_buffer_private active_positions physical_positions_computed selected_id_private logical_prefix_after_selection_private persistent_kv released")
        assert state["physical_positions_computed"] == [0, 1]
        assert state["persistent_kv"] is False and state["released"] is False
        assert len(canonical(state)) <= 1024
    fields(result["final"], "recipient token_ids generated_ids selection_count persistent_kv")
    fields(result["adapter"], "native_bindings rotary_supplement native_max_positions reference_max_positions scale_origin digest_scope")
    fields(result["adapter"]["rotary_supplement"], "label row cos_words sin_words")
    envelope = {k: v for k, v in result.items() if k not in ("nodes", "source_encodings", "states")}
    assert len(canonical(envelope)) <= 4096

    def scalars(value):
        if type(value) is dict:
            assert len(value) <= 10
            for key, item in value.items():
                assert len(key) <= 64 and key.isascii()
                scalars(item)
        elif type(value) is list:
            assert len(value) <= 68
            for item in value:
                scalars(item)
        elif type(value) is str:
            assert value.isascii() and len(value) <= 64
        elif type(value) is int:
            checked(value)
            assert len(str(value)) <= 16
        else:
            assert type(value) is bool

    scalars(result)
    payload = canonical(result)
    assert payload.isascii() and len(payload) <= MAX_BYTES
    return payload


def main():
    assert sys.version_info[:2] == (3, 13), "use project Python 3.13"
    c, bindings, supplement = inputs()
    result = run_semantic(c, graph(c))
    result["adapter"] = {"native_bindings": bindings, "rotary_supplement": supplement,
                         "native_max_positions": 4, "reference_max_positions": 3,
                         "scale_origin": "derived-coefficient-not-appended-source",
                         "digest_scope": "reference-only-not-native-source-binding"}
    payload = bounded(result)
    (HERE / "tiny-selected-expected.json").write_bytes(payload)
    print(f"tiny-selected-expected.json: {len(payload)} bytes; 34 nodes/selection; 68 records; "
          "17 encodings; 16 native names / 24 calls / 62 words; 2 states; bound 58368")


if __name__ == "__main__":
    main()
