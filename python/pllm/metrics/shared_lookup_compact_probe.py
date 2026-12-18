"""Local matched schedule, packet preparation, and retirement measurements."""

from __future__ import annotations

import hashlib
from contextlib import ExitStack
from dataclasses import replace
from time import perf_counter

from pllm.runtime.shared_cycle_wide import CycleLookups
from pllm.runtime.shared_dpf_native import native_point_preparation
from pllm.runtime.shared_indexed import IndexedLookup
from pllm.runtime.shared_mpc import SharedMPCError
from pllm.runtime.shared_native_arithmetic import NativeArithmeticExecutor
from pllm.runtime.shared_native_score import NativeScoreExecutor
from pllm.runtime.shared_norm_probe import exact_probe_schedule

from .shared_context_probe import reuse_prefix_attention
from .shared_cycle_probe import _cycle_demand, _wide_packets
from .shared_sustained_probe import sustained_fixture


def _fixture(decisions, compact):
    plan, _ = sustained_fixture(decisions=decisions, score_method="fusion", reciprocal_method="indexed")
    plan = replace(reuse_prefix_attention(plan), compact_lookups=compact)
    stages, lookup_stages = [], []
    for floors, products in plan.schedule(lookup_stages=lookup_stages):
        slots, carries = exact_probe_schedule(floors, "hybrid_tree")
        stages.append((slots, products, carries))
    return stages, lookup_stages


def _measure(decisions, compact):
    stages, lookup_stages = _fixture(decisions, compact)
    demand = _cycle_demand(stages, lookup_stages)
    lookups = tuple(slot for stage in lookup_stages for slot in stage)
    indexed = tuple(slot for slot in lookups if isinstance(slot, IndexedLookup))
    keys = demand["lookup_key_bytes_per_party"]
    body = sum(slot.body_bytes for slot in lookups)
    result = dict(
        decisions=decisions, compact=compact,
        opened_floor_and_lookup_elements=demand["floor_elements"],
        score_key_bytes_per_party=keys - sum(slot.key_bytes for slot in indexed),
        indexed_key_bytes_per_party=sum(slot.key_bytes for slot in indexed),
        lookup_key_bytes_per_party=keys,
        lookup_shift_bytes_per_party=body - keys,
        lookup_body_bytes_per_party=body,
    )
    if demand["floor_elements"] > demand["floor_element_limit"]:
        return dict(result, status="preparation_refused", reason="exact session exceeds aggregate opening budget")

    digest = hashlib.sha256(f"compact-lookup-probe:{decisions}:{compact}".encode()).hexdigest()
    binding = CycleLookups.bind(digest, lookup_stages, stages)
    began = perf_counter()
    admission, packets, steps, material = _wide_packets(digest, stages, method="fused", lookups=binding)
    issued = perf_counter()
    holders, inventories = [], []
    discarded = sum(step["packed_point_key_bytes_per_party"] for step in steps)
    entries = sum(step["inventory_entries"] for step in steps)
    try:
        for role, packet in enumerate(packets):
            start = perf_counter()
            packet.stage(admission.session_id, role)
            ready = packet.prepare_offline()
            inventory = packet.take_inventory()
            inventories.append(inventory)
            if ready.array_bytes + ready.point_key_body_bytes + discarded != material or inventory.remaining != entries:
                raise SharedMPCError("local lookup packet differs from admitted material or inventory")
            holders.append(dict(
                record_bytes=packet.encoded.encoded_bytes, ready_bytes=ready.body_bytes,
                expansion_seconds=perf_counter() - start, ready_entries=inventory.remaining,
            ))
    finally:
        retire = perf_counter()
        for inventory in inventories:
            inventory.cancel()
        for packet in packets:
            packet.cancel()
    result.update(
        status="measured", dealer_issue_and_encode_seconds=issued - began,
        retirement_seconds=perf_counter() - retire, holders=holders,
        full_body_bytes_per_party=material,
        full_key_bytes_per_party=admission.per_party_key_bytes + keys,
        exchanges=sum(step["dependent_duplex_rounds"] for step in steps),
        retired_entries_by_party=[inventory.remaining for inventory in inventories],
        packet_bytes_after_retirement=[packet.retained_body_bytes for packet in packets],
    )
    if any(result["retired_entries_by_party"] + result["packet_bytes_after_retirement"]):
        raise SharedMPCError("local lookup packet or inventory did not retire")
    return result


def run_shared_lookup_compact_probe(*, threads: int = 4) -> dict:
    """Compare real 16/32/48-decision schedules under identical native settings."""
    with ExitStack() as scope:
        if threads:
            scope.enter_context(native_point_preparation(threads=threads))
            scope.enter_context(NativeArithmeticExecutor(threads=threads).activate())
            scope.enter_context(NativeScoreExecutor(threads=threads).activate())
        arms = [_measure(decisions, compact) for decisions in (16, 32, 48) for compact in (False, True)]
    return dict(
        schema="pllm.shared_lookup_compact_probe.v1",
        scope="local SDK schedule and packet preparation; no transport or online inference",
        native_threads=threads,
        arms=arms,
    )
