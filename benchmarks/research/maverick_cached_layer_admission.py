"""Inspect learned-layer compatibility with the current sealed Maverick reference.

Reads only local config and the bounded safetensors header. Does not read weight
values, authenticate the payload, or run inference. Run from the repository root:

    python -m benchmarks.research.maverick_cached_layer_admission
"""

import argparse
import json
from pathlib import Path


REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
DEFAULT_SNAPSHOT = (
    Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct"
    / "snapshots" / REVISION
)
TILE = 64
PREFILL_POSITIONS = 8
CLAIMS_PER_PAIR = 2
REFERENCE_PROJECTION_LIMIT = 256
REFERENCE_HEAD_DIMENSION = 128


def inspect(snapshot: Path) -> dict:
    with (snapshot / "config.json").open("rb") as config:
        config_bytes = config.read(1 << 16)
        if config.read(1):
            raise ValueError("config exceeds probe limit")
    config = json.loads(config_bytes)
    with (snapshot / "model.safetensors").open("rb") as weights:
        prefix = weights.read(8)
        header_size = int.from_bytes(prefix, "little")
        if len(prefix) != 8 or not 0 < header_size <= 1 << 20:
            raise ValueError("invalid or oversized safetensors header")
        header_bytes = weights.read(header_size)
        if len(header_bytes) != header_size:
            raise ValueError("truncated safetensors header")
    tensors = json.loads(header_bytes)
    if snapshot.name != REVISION or config["model_type"] != "qwen2":
        raise ValueError("expected the cached Qwen2.5 checkpoint pin")

    hidden = config["hidden_size"]
    intermediate = config["intermediate_size"]
    heads = config["num_attention_heads"]
    kv_heads = config["num_key_value_heads"]
    head_dimension, remainder = divmod(hidden, heads)
    if remainder or heads % kv_heads:
        raise ValueError("inconsistent head geometry")
    projections = (
        ("self_attn.q_proj", hidden, hidden),
        ("self_attn.k_proj", kv_heads * head_dimension, hidden),
        ("self_attn.v_proj", kv_heads * head_dimension, hidden),
        ("self_attn.o_proj", hidden, hidden),
        ("mlp.gate_proj", intermediate, hidden),
        ("mlp.up_proj", intermediate, hidden),
        ("mlp.down_proj", hidden, intermediate),
    )
    layer = "model.layers.0."
    records = []
    for role, rows, columns in projections:
        weight = tensors[f"{layer}{role}.weight"]
        dtype = weight["dtype"]
        if weight["shape"] != [rows, columns] or rows % TILE or columns % TILE:
            raise ValueError(f"{role}: unexpected shape or partial tile")
        start, end = weight["data_offsets"]
        if dtype != "BF16" or end - start != 2 * rows * columns:
            raise ValueError(f"{role}: expected a BF16 extent")
        bias = tensors.get(f"{layer}{role}.bias")
        if bias is not None and (bias["dtype"], bias["shape"]) != ("BF16", [rows]):
            raise ValueError(f"{role}: unexpected bias metadata")
        tiles = (rows // TILE) * (columns // TILE)
        records.append({
            "role": role,
            "shape": weight["shape"],
            "dtype": dtype,
            "bias": bias is not None,
            "tiles": tiles,
            "pairs": tiles * PREFILL_POSITIONS // CLAIMS_PER_PAIR,
            "within_reference_projection_limit": max(rows, columns) <= REFERENCE_PROJECTION_LIMIT,
        })
    return {
        "revision_path": REVISION,
        "scope": "unverified local header metadata; no numeric or verifier execution",
        "header_bytes": header_size,
        "geometry": {
            "hidden_size": hidden,
            "intermediate_size": intermediate,
            "attention_heads": heads,
            "key_value_heads": kv_heads,
            "head_dimension": head_dimension,
            "reference_head_dimension": REFERENCE_HEAD_DIMENSION,
        },
        "head_norm_tensors": sorted(
            name for name in tensors
            if name.startswith(f"{layer}self_attn.")
            and name.partition(f"{layer}self_attn.")[2] in {"q_norm.weight", "k_norm.weight"}
        ),
        "norm_tensors": {role: tensors[f"{layer}{role}.weight"]["shape"] for role in (
            "input_layernorm", "post_attention_layernorm",
        )},
        "projections": records,
        "planned_layer_tiles": sum(record["tiles"] for record in records),
        "planned_layer_pairs": sum(record["pairs"] for record in records),
        "positions": PREFILL_POSITIONS,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    args = parser.parse_args()
    print(json.dumps(inspect(args.snapshot), indent=2))


if __name__ == "__main__":
    main()
