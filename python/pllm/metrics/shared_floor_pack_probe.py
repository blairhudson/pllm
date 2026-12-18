"""Matched replenishment measurements for the lossless short-floor codec."""

from __future__ import annotations

from pllm.runtime.shared_adaptive import ADAPTIVE_BODY_LIMIT, ADAPTIVE_FLOOR_LIMIT, ADAPTIVE_KEY_LIMIT
from pllm.runtime.shared_compact_prep import _DIGEST_BYTES, _HEADER
from pllm.runtime.shared_mpc import SharedMPCError

from .shared_cycle_probe import run_shared_cycle_probe

KEY_TARGET_BYTES = 1_600_000
_METHODS = ("global_wide_fused", "global_wide_floor_pack", "global_full_wide_fused")


def _measure_fill(fill: dict, steps: list[dict]) -> dict:
    keys = sum(step["material_per_party"]["key_bytes"] for step in steps)
    body = sum(step["material_per_party"]["body_bytes"] for step in steps)
    discarded = sum(step["packed_point_key_bytes_per_party"] for step in steps)
    if (
        keys != fill["keys_and_direct_tables_per_party"] or keys > ADAPTIVE_KEY_LIMIT
        or body != fill["material_body_bytes_per_party"] or body > ADAPTIVE_BODY_LIMIT
        or fill["floor_elements"] > ADAPTIVE_FLOOR_LIMIT
    ):
        raise SharedMPCError("floor packing issuance differs from the admitted schedule")
    delivered, ready = [], []
    for transfer, holder in zip(fill["dealer_delivery"]["transfers"], fill["holders"], strict=True):
        # This all-arithmetic-wide schedule has dense arrays and exact-sized
        # short DPF/DCF and lookup bodies. No packed split-byte keys are present.
        payload = transfer["encoded_bytes"] - _HEADER.size - _DIGEST_BYTES
        wire_keys = payload - (body - keys)
        prefixes = holder["prepared_point_prefix_bytes"]
        ready_keys = holder["ready_bytes"] - (body - keys)
        if (
            wire_keys != keys or transfer["tcp_stream_bytes"] != transfer["encoded_bytes"] + 4
            or ready_keys != keys - discarded + prefixes or ready_keys > ADAPTIVE_KEY_LIMIT
            or holder["ready_bytes"] > ADAPTIVE_BODY_LIMIT
        ):
            raise SharedMPCError("floor packing delivered or READY material differs from issuance")
        delivered.append(wire_keys)
        ready.append(ready_keys)
    if len(delivered) != 2:
        raise SharedMPCError("floor packing did not account for both holders")
    return dict(
        session_id=fill["session_id"], issued_key_bytes_per_holder=keys,
        delivered_key_bytes_by_holder=delivered, ready_key_and_prefix_bytes_by_holder=ready,
        short_point_keys_discarded_per_holder=discarded,
    )


async def run_shared_floor_pack_probe(
    *, decisions: int = 32, cycles: int = 2, native_threads: int = 4,
) -> dict:
    """Measure the bounded baseline, repacked schedule and full-budget control."""
    report = await run_shared_cycle_probe(
        decisions=decisions, cycles=cycles, rtt_ms=30, native_threads=native_threads, methods=_METHODS,
        reuse_attention=True, native_arithmetic=bool(native_threads), native_score=bool(native_threads),
        compact_lookups=True, fuse_norm_tail=True,
    )
    rounds = {}
    reference = None
    for arm in report["arms"]:
        if arm["status"] != "measured":
            if decisions != 48 or arm["demand"]["floor_elements"] <= ADAPTIVE_FLOOR_LIMIT:
                raise SharedMPCError(f"unexpected floor packing refusal in {arm['method']}: {arm['error']}")
            continue
        counts, material, parity = [], [], []
        fill = arm["initial"]
        for cycle in arm["cycles"]:
            steps = cycle["execution"]["steps"]
            material.append(_measure_fill(fill, steps))
            counts.append(sum(step["dependent_duplex_rounds"] for step in steps))
            parity.append(tuple((step["tokens"], step["kv_sha256_by_decision"]) for step in steps))
            fill = cycle["replacement"]
        material.append(_measure_fill(fill, steps))
        if len(set(counts)) != 1 or (reference is not None and parity != reference):
            raise SharedMPCError("floor packing arms or cycles disagree on sustained execution")
        reference = parity
        rounds[arm["method"]] = counts[0]
        arm.update(exchanges_per_response=counts[0], key_material_by_fill=material)
    report.update(schema="pllm.shared_floor_pack_probe.v1", key_target_bytes_per_holder=KEY_TARGET_BYTES)
    if decisions == 48 and rounds:
        raise SharedMPCError("48-decision floor packing schedule unexpectedly passed admission")
    if decisions == 32:
        packed = report["arms"][1]
        report["met_32_decision_target"] = (
            packed["peak_key_bytes_per_party"] <= KEY_TARGET_BYTES
            and rounds[_METHODS[1]] < rounds[_METHODS[0]]
        )
    return report
