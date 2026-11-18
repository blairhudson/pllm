"""Generated SDK source adapter for the existing clear Q12 semantic oracle.

No application/native/producer imports or observed selections. This computes
full-prefix reference states, not a native trace, source digest or persistent-KV
parity proof. Signed50 overflow is rejected by the unchanged oracle, not wrapped.
"""
import math
import struct

from oracle import DENSE_PROFILE, GRAPH, validate_contract
from semantic_reference import run_semantic, validate_graph
from tiny_selected import graph as _h2_graph


SOURCE_BINDINGS = (
    ("model.embed_tokens.weight", "embedding"),
    ("model.layers.0.input_layernorm.weight", "layer.0.norm1.gamma"),
    ("model.layers.0.post_attention_layernorm.weight", "layer.0.norm2.gamma"),
    ("model.norm.weight", "final.gamma"),
) + tuple(
    (f"model.layers.0.{source}.{suffix}", f"layer.0.{role}.{suffix}")
    for role, source in (
        ("q", "self_attn.q_proj"), ("k", "self_attn.k_proj"),
        ("v", "self_attn.v_proj"), ("o", "self_attn.o_proj"),
        ("gate", "mlp.gate_proj"), ("up", "mlp.up_proj"), ("down", "mlp.down_proj"),
    )
    for suffix in (("weight", "bias") if role in ("q", "k", "v") else ("weight",))
)


def _word(value):
    return struct.pack(">f", value).hex()


def _tensor(shape, codes):
    assert math.prod(shape) == len(codes)
    return {"dtype": "f32", "shape": shape,
            "words": [_word(code / 4096) for code in codes]}


def dense_fixture_configuration():
    """Exact generated source declaration, including source epsilon (not Q12 +1)."""
    return {"model_type": "qwen2", "hidden_size": 2, "intermediate_size": 2,
            "num_hidden_layers": 1, "num_attention_heads": 1, "num_key_value_heads": 1,
            "vocab_size": 3, "max_position_embeddings": 4, "hidden_act": "silu",
            "rms_norm_eps": 1e-6, "rope_theta": 10000, "tie_word_embeddings": True,
            "bos_token_id": 1, "eos_token_id": 0}


def dense_fixture_contract(prefix):
    """Independent F32 words/formulas; no checkpoint or producer-result reads."""
    tensors = {
        "embedding": _tensor([3, 2], [((row * 7 + col * 5) % 17 - 8) * 256
                                      for row in range(3) for col in range(2)]),
        "layer.0.norm1.gamma": _tensor([2], [4096, 4160]),
        "layer.0.norm2.gamma": _tensor([2], [4032, 4096]),
        "final.gamma": _tensor([2], [4160, 4032]),
    }
    for role, kind, offset in (("q", 0, 0), ("k", 0, 2), ("v", 0, 4),
                               ("o", 1, 0), ("gate", 4, 0), ("up", 2, 0), ("down", 3, 0)):
        tensors[f"layer.0.{role}.weight"] = _tensor([2, 2], [
            ((row * 7 + col * 3 + kind * 5) % 11 - 5) * 64
            for row in range(offset, offset + 2) for col in range(2)])
        if role in ("q", "k", "v"):
            tensors[f"layer.0.{role}.bias"] = _tensor([2], [
                ((row + kind) % 5 - 2) * 32 for row in range(offset, offset + 2)])
    # Full four-position capacity. With head_dim=2, both split-half features
    # have frequency theta**0 = 1; active recomputation uses positions 0 and 1.
    for role, function in (("cos", math.cos), ("sin", math.sin)):
        tensors[f"rope.{role}"] = {
            "dtype": "f32", "shape": [4, 2],
            "words": [_word(function(float(position)))
                      for position in range(4) for _ in range(2)],
        }
    contract = {
        "id": "sdk-dense-generated", "family": "qwen2", "profile": DENSE_PROFILE,
        "graph_status": GRAPH,
        "dimensions": {"hidden": 2, "intermediate": 2, "layers": 1, "heads": 1,
                       "kv_heads": 1, "head_dim": 2, "vocab": 3, "max_positions": 4},
        "prefix": list(prefix), "generation_count": 2, "eos_id": 0, "tied_head": True,
        "attention_scale": {"dtype": "f32", "shape": [1],
                            "words": [_word(1.0 / math.sqrt(2))]},
        "norm_contract": "d13-rms-sumsq-plus-one",
        "rope_contract": "d13-split-half-per-product-floor", "tensors": tensors,
    }
    validate_contract(contract)
    return contract


def dense_fixture_graph():
    """Reuse the prescribed h2/l1 graph, including QKV biases and tied head.

    Only graph construction is shared with the tiny adapter; its different
    prefix/EOS/capacity fixture and golden outputs are never used.
    """
    contract = dense_fixture_contract([1])
    graph = _h2_graph(contract)
    validate_graph(contract, graph)
    return graph


def dense_fixture_reference(prefix):
    """Two selections, logits and lowest-index tie/gap checks before SDK work."""
    result = run_semantic(dense_fixture_contract(prefix), dense_fixture_graph())
    checks = []
    for state in result["states"]:
        selection = state["selection"]
        logits, = [node["values"] for node in result["nodes"]
                   if node["selection"] == selection and node["id"] == "output_head"]
        maximum = max(logits)
        winners = [index for index, value in enumerate(logits) if value == maximum]
        chosen = state["selected_id_private"]
        assert chosen == winners[0]
        gap = maximum - max(value for index, value in enumerate(logits) if index != chosen)
        assert gap > 0 or len(winners) > 1
        checks.append({"selection": selection, "logits": list(logits),
                       "selected_id": chosen, "maximum_ids": winners,
                       "strict_gap": gap, "tie_rule": "lowest-index-maximum"})
    result["selection_checks"] = checks
    return result
