"""Independent semantic-plan wire reference for the generated mixed IEEE 1+2 fixture.

This is the untransformed decoder plan (batch 1, prefill 1, decode 1,
resident KV capacity 2). It does not read a candidate plan or a checkpoint.
Native comparison seam: the existing import selector
``fss_decoder::import::tests::mixed_ieee_1_plus_2_matches_independent_source_pins``,
at ``builder.admitted().unwrap().plan.digest().as_str()`` before tensor append.
``fss_decoder/program.rs`` feeds those 64 ASCII hex bytes into its program hash.
This pin covers semantic operation order; the numeric ledger, protected schedule
and tape are separate program inputs.
"""

from hashlib import sha256
import json

from source_digest_reference import CONFIG

PLAN_SCHEMA = "pllm.decoder_plan.v1"
CONFIG_SCHEMA = "pllm.qwen_config.v1"
CONFIG_SHA256 = "3faba80dd204758c1ac44208cfb081f67ed01dcfe34d94eaceee47d992294fe2"
PLAN_SHA256 = "f064ff8ee1153f7047635c01c0993aaae79fea5414c388ce9e09419c31a38728"
EPSILON = "1e-6"
EMBEDDING = "model.embed_tokens.weight"
POSITIONS = "input.positions"
MASK = "input.attention_mask"
LENGTHS = "input.sequence_lengths"
HEAD_LAYOUT = "batch_heads_sequence_feature"
STATE_LAYOUT = "batch_kv_heads_sequence_feature"


def canonical_stream(domain, document):
    return domain.encode("ascii") + b"\0" + json.dumps(
        document, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def normalized_config():
    # The Qwen config wire encodes decimal epsilon as a string and integral
    # theta as a number. Both absent sliding-window options are omitted.
    return {**CONFIG, "rms_norm_eps": EPSILON}


def phase_graph(decode):
    # Fixture widths/head counts are fixed. Only the attention view grows
    # from one key in prefill to two in decode; resident state keeps capacity 2.
    keys = 2 if decode else 1
    hidden = [1, 1, 2]
    heads = [1, 1, 1, 2]
    resident = [1, 1, 2, 2]
    visible = [1, 1, keys, 2]
    scores = [1, 1, 1, keys]
    operations = []
    state_inputs = []
    state_outputs = []

    def op(id_, operator, inputs, shape, attributes=None, *, state_kind=None):
        operations.append({
            "id": id_, "operator": operator,
            "layer": 0 if id_.startswith("layer.0.") else None,
            "state_kind": state_kind, "inputs": list(inputs),
            "output_shape": list(shape), "attributes": attributes or {},
        })

    def norm(id_, source, weight):
        op(id_, "rms_norm", [source], hidden,
           {"weight": weight, "weight_offset": 0, "epsilon": EPSILON})

    def linear(id_, source, weight_stem, *, biased=False):
        op("layer.0." + id_, "linear", [source], hidden, {
            "weight": "model.layers.0." + weight_stem + ".weight",
            "bias": "model.layers.0." + weight_stem + ".bias" if biased else None,
        })

    op("token_lookup", "token_lookup", ["input.tokens"], hidden, {"weight": EMBEDDING})
    norm("layer.0.input_norm", "token_lookup", "model.layers.0.input_layernorm.weight")
    for role in ("q", "k", "v"):
        linear(role + "_linear", "layer.0.input_norm", f"self_attn.{role}_proj", biased=True)
    for role in ("q", "k", "v"):
        op(f"layer.0.{role}_heads", "reshape", [f"layer.0.{role}_linear"], heads,
           {"layout": HEAD_LAYOUT})
    for role in ("q", "k"):
        op(f"layer.0.rope_{role}", "rotary_embedding", [f"layer.0.{role}_heads", POSITIONS],
           heads, {
               "theta": 10000, "rotary_dimensions": 2, "pairing": "split_half",
               "position_policy": "sequential_absolute",
               "coefficient_profile": "pllm.numeric.rope.q30.libm.v1",
               "input_layout": HEAD_LAYOUT, "output_layout": HEAD_LAYOUT,
               "tail_policy": "unchanged",
           })

    coordinates = [POSITIONS, MASK, LENGTHS]
    coordinate_fields = {
        "absolute_write_positions_input": POSITIONS, "padding_mask_input": MASK,
        "valid_lengths_input": LENGTHS,
    }
    for kind, current in (("key", "layer.0.rope_k"), ("value", "layer.0.v_heads")):
        state = f"state.layer.0.{kind}"
        append = f"layer.0.{kind}_append"
        typed = {"kind": kind, "layer": 0, "shape": list(resident), "maximum_sequence": 2}
        if decode:
            state_inputs.append({"id": state, **typed})
        state_outputs.append({"id": append, **typed})
        prefix = [state] if decode else []
        op(append, "kv_cache_append", [*prefix, current, *coordinates], resident, {
            "state": state, "mode": "append" if decode else "initialize",
            "state_capacity": 2, "state_layout": STATE_LAYOUT,
            "attention_domain": {
                "layout": STATE_LAYOUT, "maximum_sequence": keys, "includes_current": True,
            },
            **coordinate_fields,
        }, state_kind=kind)
    for kind in ("key", "value"):
        op(f"layer.0.{kind}_view", "cache_suffix", [f"layer.0.{kind}_append", *coordinates],
           visible, {
               "axis": 2, "maximum_sequence": keys, "semantics": "visible_valid_prefix",
               **coordinate_fields,
           }, state_kind=kind)

    op("layer.0.attention_scores", "attention_scores", ["layer.0.rope_q", "layer.0.key_view"],
       scores, {"group_size": 1})
    op("layer.0.attention_scale", "attention_scale", ["layer.0.attention_scores"], scores,
       {"head_dim": 2})
    op("layer.0.causal_mask", "causal_mask", ["layer.0.attention_scale", POSITIONS], scores)
    op("layer.0.softmax", "softmax", ["layer.0.causal_mask"], scores, {"axis": -1})
    op("layer.0.attention_values", "attention_values", ["layer.0.softmax", "layer.0.value_view"],
       heads, {"group_size": 1})
    op("layer.0.attention_hidden", "reshape", ["layer.0.attention_values"], hidden,
       {"layout": "batch_sequence_hidden"})
    linear("o_proj", "layer.0.attention_hidden", "self_attn.o_proj")
    op("layer.0.attention_residual", "residual_add", ["token_lookup", "layer.0.o_proj"], hidden)
    norm("layer.0.post_norm", "layer.0.attention_residual",
         "model.layers.0.post_attention_layernorm.weight")
    linear("gate_proj", "layer.0.post_norm", "mlp.gate_proj")
    linear("up_proj", "layer.0.post_norm", "mlp.up_proj")
    op("layer.0.silu", "silu", ["layer.0.gate_proj"], hidden)
    op("layer.0.gated_multiply", "multiply", ["layer.0.silu", "layer.0.up_proj"], hidden)
    linear("down_proj", "layer.0.gated_multiply", "mlp.down_proj")
    op("layer.0.mlp_residual", "residual_add",
       ["layer.0.attention_residual", "layer.0.down_proj"], hidden)
    norm("final_norm", "layer.0.mlp_residual", "model.norm.weight")
    if decode:
        op("last_hidden", "last_token", ["final_norm"], [1, 2], {"axis": 1})
    else:
        op("last_hidden", "last_token", ["final_norm", LENGTHS], [1, 2],
           {"axis": 1, "selection": "last_valid", "valid_lengths_input": LENGTHS})
    op("output_head", "output_head", ["last_hidden"], [1, 3], {
        "weight": EMBEDDING, "tied": True, "input_layout": "batch_hidden",
        "output_layout": "batch_vocabulary", "compute_dtype": "model_native",
        "output_dtype": "model_native",
    })
    policy = {"policy": "pllm.greedy.v1", "source": "execution_policy"}
    op("token_selection", "greedy_token_selection", ["output_head"], [1], dict(policy))
    op("token_feedback", "token_feedback", ["token_selection"], [1, 1], dict(policy))
    return {
        "mode": "decode" if decode else "prefill", "batch": 1,
        "query_sequence": 1, "maximum_key_sequence": keys, "operations": operations,
        "state_inputs": state_inputs, "state_outputs": state_outputs, "output": "token_feedback",
    }


def semantic_plan():
    return {
        "schema_version": PLAN_SCHEMA, "model_family": "qwen2", "adapter": "pllm.qwen2.v1",
        "config_digest": sha256(canonical_stream(CONFIG_SCHEMA, normalized_config())).hexdigest(),
        "transformations": [], "prefill": phase_graph(False), "decode": phase_graph(True),
        "token_feedback": True,
    }
