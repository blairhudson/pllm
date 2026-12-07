"""Price exact GKM transport widths from pinned public weights; no inference or WAN run."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from math import prod
from pathlib import Path

import numpy as np
from pllm import ExecutionBudget, _native

from examples.papers.gkm import seeded
from scripts.probe_gkm_checkpoint_bounds import PIN, SIZES, decode_round
from pllm.runtime.source_io import _checkpoint_files

CHECKPOINT_SHA256 = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"
CONFIG_SHA256 = "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45"
SCALAR_HEADER_BYTES = 296  # PLGKM001, including seed-only frames
HTTP_BYTES_PER_EXCHANGE = 640  # planning allowance; historical mean about 514
CONTROL_OVERHEAD_BYTES = 8192  # non-publication HTTP bodies and setup framing


def packed_bytes(bits):
    return (bits + 7) // 8


def width_histograms(path, decoder):
    """Read bounded batches of source rows using the existing Q11 conversion."""
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != CHECKPOINT_SHA256:
            raise ValueError("checkpoint differs from pinned Qwen")
        source.seek(0)
        header_size = int.from_bytes(source.read(8), "little")
        header = json.loads(source.read(header_size))
        data_offset = 8 + header_size
        histograms = []
        for matrix in decoder["matrices"]:
            histogram = Counter()
            columns = matrix["columns"]
            for member in matrix["members"]:
                tensor = header[member["weight"]]
                if tensor["shape"] != [member["rows"], columns]:
                    raise ValueError("checkpoint matrix differs from compiler geometry")
                row_bytes = SIZES[tensor["dtype"]] * columns
                source.seek(data_offset + tensor["data_offsets"][0])
                chunk_rows = max(1, (1 << 20) // row_bytes)
                for start in range(0, member["rows"], chunk_rows):
                    count = min(chunk_rows, member["rows"] - start)
                    raw = source.read(count * row_bytes)
                    if len(raw) != count * row_bytes:
                        raise ValueError("checkpoint row read truncated")
                    _, rounded, finite = decode_round(raw, tensor["dtype"])
                    if not finite.all() or rounded.min() < -32768 or rounded.max() > 32767:
                        raise ValueError("checkpoint row is outside GKM Q11/i16 contract")
                    row_l1 = np.abs(rounded.astype(np.int64)).reshape(count, columns).sum(axis=1)
                    histogram.update(
                        1 + (int(norm) * decoder["input_bound"]).bit_length() for norm in row_l1
                    )
            if histogram.total() != matrix["rows"] or max(histogram) > 64:
                raise ValueError("matrix does not have a complete signed width map")
            histograms.append(histogram)
    return histograms


def price_case(runtime, widths, source_bytes, *, batched):
    decoder = runtime["decoder"]
    matrices = decoder["matrices"]
    # Publication wire v1: 34-byte compressed-point budget, including length
    # byte, plus unchanged row hashes and input/output bounds. Sent to both roles.
    vocabulary = decoder["vocabulary"]
    columns = sum(matrix["columns"] for matrix in matrices)
    rows = sum(matrix["rows"] for matrix in matrices)
    publication = (
        136 + 32 * vocabulary + 34 * (max(m["rows"] for m in matrices) + columns)
        + 80 * len(matrices) + 8 * (rows + columns)
    )
    ledger = Counter(
        source_to_client_payload=source_bytes,
        client_to_workers_publication=2 * publication,
        client_to_workers_start=2 * (SCALAR_HEADER_BYTES + 33 * decoder["window_steps"]) + 32,
        http_setup_allowance=CONTROL_OVERHEAD_BYTES,
    )
    exchanges = 0
    packed_reply_saving = packed_input_saving = 0
    scalar_claims = 0
    for desc in runtime["batch_execution"]["descriptors"]:
        count = desc["rows"]
        scalar_claims += count
        if desc["kind"] == "lookup":
            input_row_bytes = packed_bytes(vocabulary)
            reply_row_bytes = 4 * decoder["width"]
            ledger["lookup_payload"] += count * (input_row_bytes + 2 * reply_row_bytes)
        else:
            matrix = matrices[desc["stage"]]
            histogram = widths[desc["stage"]]
            packed_reply = packed_bytes(sum(bits * rows for bits, rows in histogram.items()))
            packed_input = packed_bytes(max(histogram) * matrix["columns"])
            input_row_bytes = 8 * matrix["columns"]
            reply_row_bytes = 8 * matrix["rows"]
            ledger["explicit_input_payload"] += count * input_row_bytes
            ledger["linear_reply_payload"] += 2 * count * reply_row_bytes
            packed_reply_saving += 2 * count * (reply_row_bytes - packed_reply)
            packed_input_saving += count * (input_row_bytes - packed_input)
        payload = count * (input_row_bytes + 2 * reply_row_bytes)
        if batched:
            all_frames = sum(desc["request_bytes"]) + sum(desc["reply_bytes"])
            ledger["step_protocol_framing"] += all_frames - payload
            exchanges += 2
        else:
            ledger["step_protocol_framing"] += 4 * SCALAR_HEADER_BYTES * count
            exchanges += 2 * count

    if scalar_claims != decoder["window_steps"]:
        raise ValueError("compiler batch and scalar claim counts differ")
    ledger["http_step_allowance"] = exchanges * HTTP_BYTES_PER_EXCHANGE
    total = ledger.total()
    joint_saving = packed_reply_saving + packed_input_saving
    return {
        "baseline_bytes": total,
        "baseline_components_bytes": dict(ledger),
        "step_http_exchanges": exchanges,
        "reply_bytes_saved": packed_reply_saving,
        "reply_only_bytes": total - packed_reply_saving,
        "reply_only_fraction_saved": packed_reply_saving / total,
        "explicit_input_bytes_saved": packed_input_saving,
        "joint_bytes": total - joint_saving,
        "joint_fraction_saved": joint_saving / total,
    }


def audit(snapshot):
    config = (snapshot / "config.json").read_bytes()
    if hashlib.sha256(config).hexdigest() != CONFIG_SHA256:
        raise ValueError("config differs from pinned Qwen")
    tokenizer = snapshot / "tokenizer.json"
    with tokenizer.open("rb") as file:
        tokenizer_digest = hashlib.file_digest(file, "sha256").hexdigest()
    report = {
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "revision": PIN,
        "scope": "estimated framed application traffic with source-ready workers",
    }
    widths = None
    for input_rows, outputs in ((4, 2), (150, 8)):
        experiment = seeded(budget=ExecutionBudget(
            requests=1, max_input_tokens=input_rows, max_new_tokens=outputs,
        )).with_params(pipeline__components__linear__execution="source_stage_batch_v1")
        # Geometry only; this does not create runtime owners or admit any request.
        runtime = json.loads(_native.gkm_runtime_contract(
            experiment.canonical_bytes(), config, input_rows, outputs,
            CHECKPOINT_SHA256, tokenizer_digest,
        ))
        decoder = runtime["decoder"]
        source_float_bytes = 4 * sum(prod(shape) for shape in decoder["source_shapes"].values())
        source_files = _checkpoint_files(snapshot, source_float_bytes, "decoder")
        source_bytes = sum(identity[9] for _, identity in source_files)
        if widths is None:
            widths = width_histograms(snapshot / "model.safetensors", decoder)
            report["signed_output_width_histogram"] = dict(sorted(sum(widths, Counter()).items()))
            report["client_checkpoint_files_bytes"] = {
                name: identity[9] for name, identity in source_files
            }
        report[f"{input_rows}+{outputs}"] = {}
        for boundary, delivery in (("client_empty", source_bytes), ("client_source_ready", 0)):
            report[f"{input_rows}+{outputs}"][boundary] = {
                "scalar": price_case(runtime, widths, delivery, batched=False),
                "batched": price_case(runtime, widths, delivery, batched=True),
            }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help=f"local Qwen2.5-0.5B-Instruct snapshot at {PIN}")
    args = parser.parse_args()
    print(json.dumps(audit(args.snapshot), indent=2))


if __name__ == "__main__":
    main()
