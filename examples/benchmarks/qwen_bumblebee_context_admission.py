"""CPU-only pinned range and resource admission; no context execution."""

import argparse
from pathlib import Path
import secrets

from examples.benchmarks import qwen_bumblebee_generated_context as generated
from examples.benchmarks import qwen_bumblebee_resident_qk as resident


LAUNCH_BYTES = 4_819_638_888
PINS = (
    "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45",
    "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
    "4da7b571b393b322e759e7be0337fc85c4427fd4b63b1e7241825526de7acdad",
    "4ca4e34c16da5d175781d4bd8bab1af4dae14ff6f9dcef0da90d091142b5d455",
)


def _check_quote(quote, ceiling):
    subtotal, margin, reserve = (quote[name] for name in ("subtotal_bytes", "margin_bytes", "reserve_bytes"))
    components = ("base_score_subtotal_bytes", "inventory_with_copies_bytes", "frames_bytes",
                  "tensors_bytes", "metadata_bytes", "report_and_oracles_bytes",
                  "snapshot_overlap_bytes", "proof_work_bytes")
    if (quote["source_backing_bytes"] != resident.key.CHECKPOINT_BYTES
            or quote["base_score_subtotal_bytes"] != resident.resource_quote(pinned=True)["subtotal_bytes"]
            or any(quote[name] != ceiling[name] or quote[name] <= 0
                   for name in ("snapshot_overlap_bytes", "proof_work_bytes"))
            or subtotal != sum(quote[name] for name in components)
            or margin != (subtotal + 3) // 4 or reserve != generated.CONTEXT_RESERVE_BYTES
            or quote["launch_available_bytes"] != subtotal + margin + reserve
            or quote["launch_available_bytes"] > LAUNCH_BYTES):
        raise ValueError("pinned context quote differs from reviewed costs or ceiling")


def _admit(resources, read, ceiling):
    def read_reviewed():
        rows, gamma, sources, pins = read()
        if pins != PINS:
            raise ValueError("pinned context source differs from reviewed four pins")
        return rows, gamma, sources, pins

    prepared, approval = resident._prepare_approved_join(
        read_reviewed, session=secrets.token_bytes(32), request=secrets.token_bytes(32),
        resources=resources, pinned=True,
    )
    try:
        context = approval.context
        quote = approval.claim(prepared, resources)
        approval.check(prepared.composition, context)
        _check_quote(quote, ceiling)
    finally:
        approval.retire()

    try:
        approval.claim(prepared, resources)
    except ValueError:
        pass
    else:
        raise RuntimeError("retired pinned context approval was replayed")
    try:
        resident._check_issued(prepared, context=True)
    except ValueError:
        pass
    else:
        raise RuntimeError("pinned context preparation remained issued after claim")

    return {
        "status": "pinned context CPU-only admission",
        "pins": dict(zip(("publisher_config", "publisher_shard", "qk_selection", "kv_selection"), PINS, strict=True)),
        "context_sha256": context.operation("context").split(".")[0],
        "plan_sha256": prepared.composition.projection.plan.hex(),
        "pre_read_quote": ceiling,
        "exact_quote": quote,
        "approval_retired": True,
        "replay_refused": True,
    }


def run(cache_root, output):
    key = resident.key
    if (key.PUBLISHER_CONFIG_SHA256, key.PUBLISHER_SHARD_SHA256, resident.QK_SHA256, resident.KV_SHA256) != PINS:
        raise ValueError("pinned context reader pins differ from reviewed pins")
    ceiling = generated.approval_launch_quote(pinned=True)
    policy = generated.approval_policy(pinned=True)
    _check_quote(ceiling, ceiling)
    if policy.launch_available_bytes != LAUNCH_BYTES or ceiling["launch_available_bytes"] != LAUNCH_BYTES:
        raise ValueError("pinned context pre-read ceiling differs from reviewed floor")
    key._controlled_report(output, policy, lambda resources: _admit(
        resources, lambda: resident._read_joined_source(cache_root), ceiling,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    if any(not path.is_absolute() or ".." in path.parts for path in (args.cache_root, args.report)):
        parser.error("cache root and report must be explicit absolute paths without parent traversal")
    run(args.cache_root, args.report)
