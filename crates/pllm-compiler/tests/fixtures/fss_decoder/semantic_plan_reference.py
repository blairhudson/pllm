"""Independent semantic-plan wire reference for Qwen2 1+2.

This is the untransformed decoder plan (batch 1, prefill 1, decode 1,
resident KV capacity 2). It does not read a candidate plan or a checkpoint.
The generated comparator checks the admitted semantic plan before sealing.
``fss_decoder/program.rs`` feeds those 64 ASCII hex bytes into its program hash.
This pin covers semantic operation order; the numeric ledger, protected schedule
and tape are separate program inputs.
"""

from hashlib import sha256
import json

from source_digest_reference import CONFIG
from run_pinned_quote import ATTESTED_STORAGE

PLAN_SCHEMA = "pllm.decoder_plan.v1"
CONFIG_SCHEMA = "pllm.qwen_config.v1"
CONFIG_SHA256 = "3faba80dd204758c1ac44208cfb081f67ed01dcfe34d94eaceee47d992294fe2"
PLAN_SHA256 = "f064ff8ee1153f7047635c01c0993aaae79fea5414c388ce9e09419c31a38728"
PINNED_CONFIG_BYTES_SHA256 = "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45"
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


def phase_graph(decode, config):
    # Only the visible attention view grows; resident state keeps capacity 2.
    keys = 2 if decode else 1
    width = config["hidden_size"]
    heads = config["num_attention_heads"]
    kv_heads = config["num_key_value_heads"]
    head_dim = width // heads
    hidden = [1, 1, width]
    intermediate = [1, 1, config["intermediate_size"]]
    query = [1, heads, 1, head_dim]
    kv_query = [1, kv_heads, 1, head_dim]
    kv_linear = [1, 1, kv_heads * head_dim]
    resident = [1, kv_heads, 2, head_dim]
    visible = [1, kv_heads, keys, head_dim]
    scores = [1, heads, 1, keys]
    operations = []
    state_inputs = []
    state_outputs = []

    def op(id_, operator, inputs, shape, attributes=None, *, state_kind=None, layer=None):
        operations.append({
            "id": id_, "operator": operator,
            "layer": layer,
            "state_kind": state_kind, "inputs": list(inputs),
            "output_shape": list(shape), "attributes": attributes or {},
        })

    def norm(id_, source, weight, *, layer=None):
        op(id_, "rms_norm", [source], hidden,
           {"weight": weight, "weight_offset": 0, "epsilon": config["rms_norm_eps"]},
           layer=layer)

    op("token_lookup", "token_lookup", ["input.tokens"], hidden, {"weight": EMBEDDING})
    residual = "token_lookup"
    coordinates = [POSITIONS, MASK, LENGTHS]
    coordinate_fields = {
        "absolute_write_positions_input": POSITIONS, "padding_mask_input": MASK,
        "valid_lengths_input": LENGTHS,
    }
    for layer in range(config["num_hidden_layers"]):
        prefix = f"layer.{layer}."
        weights = f"model.layers.{layer}."

        def local(name, operator, inputs, shape, attributes=None, *, state_kind=None):
            op(prefix + name, operator, inputs, shape, attributes, layer=layer,
               state_kind=state_kind)

        def linear(name, source, stem, shape, *, biased=False):
            local(name, "linear", [prefix + source], shape, {
                "weight": weights + stem + ".weight",
                "bias": weights + stem + ".bias" if biased else None,
            })

        norm(prefix + "input_norm", residual, weights + "input_layernorm.weight", layer=layer)
        for role in ("q", "k", "v"):
            linear(role + "_linear", "input_norm", f"self_attn.{role}_proj",
                   hidden if role == "q" else kv_linear, biased=True)
        for role in ("q", "k", "v"):
            local(role + "_heads", "reshape", [f"{prefix}{role}_linear"],
                  query if role == "q" else kv_query, {"layout": HEAD_LAYOUT})
        for role in ("q", "k"):
            local("rope_" + role, "rotary_embedding", [f"{prefix}{role}_heads", POSITIONS],
                  query if role == "q" else kv_query, {
                      "theta": config["rope_theta"], "rotary_dimensions": head_dim,
                      "pairing": "split_half", "position_policy": "sequential_absolute",
                      "coefficient_profile": "pllm.numeric.rope.q30.libm.v1",
                      "input_layout": HEAD_LAYOUT, "output_layout": HEAD_LAYOUT,
                      "tail_policy": "unchanged",
                  })

        for kind, current in (("key", "rope_k"), ("value", "v_heads")):
            state = f"state.{prefix}{kind}"
            append = f"{kind}_append"
            typed = {"kind": kind, "layer": layer, "shape": list(resident), "maximum_sequence": 2}
            if decode:
                state_inputs.append({"id": state, **typed})
            state_outputs.append({"id": prefix + append, **typed})
            inputs = [state] if decode else []
            local(append, "kv_cache_append", [*inputs, prefix + current, *coordinates], resident, {
                "state": state, "mode": "append" if decode else "initialize",
                "state_capacity": 2, "state_layout": STATE_LAYOUT,
                "attention_domain": {
                    "layout": STATE_LAYOUT, "maximum_sequence": keys, "includes_current": True,
                },
                **coordinate_fields,
            }, state_kind=kind)
        for kind in ("key", "value"):
            local(f"{kind}_view", "cache_suffix", [f"{prefix}{kind}_append", *coordinates],
                  visible, {
                      "axis": 2, "maximum_sequence": keys, "semantics": "visible_valid_prefix",
                      **coordinate_fields,
                  }, state_kind=kind)

        group = {"group_size": heads // kv_heads}
        local("attention_scores", "attention_scores", [prefix + "rope_q", prefix + "key_view"],
              scores, group)
        local("attention_scale", "attention_scale", [prefix + "attention_scores"], scores,
              {"head_dim": head_dim})
        local("causal_mask", "causal_mask", [prefix + "attention_scale", POSITIONS], scores)
        local("softmax", "softmax", [prefix + "causal_mask"], scores, {"axis": -1})
        local("attention_values", "attention_values", [prefix + "softmax", prefix + "value_view"],
              query, group)
        local("attention_hidden", "reshape", [prefix + "attention_values"], hidden,
              {"layout": "batch_sequence_hidden"})
        linear("o_proj", "attention_hidden", "self_attn.o_proj", hidden)
        local("attention_residual", "residual_add", [residual, prefix + "o_proj"], hidden)
        norm(prefix + "post_norm", prefix + "attention_residual",
             weights + "post_attention_layernorm.weight", layer=layer)
        linear("gate_proj", "post_norm", "mlp.gate_proj", intermediate)
        linear("up_proj", "post_norm", "mlp.up_proj", intermediate)
        local("silu", "silu", [prefix + "gate_proj"], intermediate)
        local("gated_multiply", "multiply", [prefix + "silu", prefix + "up_proj"], intermediate)
        linear("down_proj", "gated_multiply", "mlp.down_proj", hidden)
        local("mlp_residual", "residual_add",
              [prefix + "attention_residual", prefix + "down_proj"], hidden)
        residual = prefix + "mlp_residual"
    norm("final_norm", residual, "model.norm.weight")
    if decode:
        op("last_hidden", "last_token", ["final_norm"], [1, width], {"axis": 1})
    else:
        op("last_hidden", "last_token", ["final_norm", LENGTHS], [1, width],
           {"axis": 1, "selection": "last_valid", "valid_lengths_input": LENGTHS})
    op("output_head", "output_head", ["last_hidden"], [1, config["vocab_size"]], {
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
    return _plan(normalized_config())


def _plan(config):
    return {
        "schema_version": PLAN_SCHEMA, "model_family": "qwen2", "adapter": "pllm.qwen2.v1",
        "config_digest": sha256(canonical_stream(CONFIG_SCHEMA, config)).hexdigest(),
        "transformations": [], "prefill": phase_graph(False, config),
        "decode": phase_graph(True, config),
        "token_feedback": True,
    }


def pinned_config_bytes(public_fixture):
    """Restore publisher spacing and numeric token in the committed public fixture."""
    return public_fixture.replace(
        b'["Qwen2ForCausalLM"]', b'[\n    "Qwen2ForCausalLM"\n  ]',
    ).replace(b'"rms_norm_eps": 1e-6', b'"rms_norm_eps": 1e-06')


def tensor_shapes(plan, phase, vocabulary):
    inventory = {}
    shapes = {}
    for op in plan[phase]["operations"]:
        kind, attrs, shape = op["operator"], op["attributes"], op["output_shape"]
        if kind == "token_lookup":
            inventory[attrs["weight"]] = [vocabulary, shape[-1]]
        elif kind == "rms_norm":
            inventory[attrs["weight"]] = [shape[-1]]
        elif kind in ("linear", "output_head"):
            inventory[attrs["weight"]] = [shape[-1], shapes[op["inputs"][0]][-1]]
            if attrs.get("bias"):
                inventory[attrs["bias"]] = [shape[-1]]
        shapes[op["id"]] = shape
    return inventory


def pinned_semantic_plan(config_bytes, storage_bytes):
    """Derive from publisher config and retained authenticated storage metadata."""
    if sha256(config_bytes).hexdigest() != PINNED_CONFIG_BYTES_SHA256:
        raise ValueError("publisher config pin differs")
    if sha256(storage_bytes).hexdigest() != ATTESTED_STORAGE:
        raise ValueError("attested storage pin differs")
    source = json.loads(config_bytes)
    config = {key: source[key] for key in (*CONFIG, "sliding_window", "use_sliding_window")}
    # The pinned numeric 1e-06 becomes "1e-6"; 1000000.0 becomes an integer.
    config.update(rope_theta=int(source["rope_theta"]), rms_norm_eps=EPSILON)
    plan = _plan(config)
    attested = json.loads(storage_bytes)
    for phase in ("prefill", "decode"):
        inventory = tensor_shapes(plan, phase, config["vocab_size"])
        if [[name, dims, "BF16"] for name, dims in sorted(inventory.items())] != attested:
            raise ValueError("semantic tensor inventory differs from attestation")
    return plan
