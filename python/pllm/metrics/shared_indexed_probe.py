"""Matched private reciprocal measurements using the existing shaped peer runner."""

from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import asdict, replace
from math import prod
from time import perf_counter
from uuid import uuid4

import numpy as np

from pllm.deployment.network import LinkConditions, integer
from pllm.deployment.wan import BENCHMARK_WAN
from pllm.runtime.shared_dpf_native import native_point_preparation
from pllm.runtime.shared_indexed import IndexedLookupSchedule, IndexedPartyInventory, issue_indexed_slot
from pllm.runtime.shared_mpc import SharedMPCError, reconstruct
from pllm.runtime.shared_norm_probe import exact_probe_schedule
from pllm.runtime.shared_session import SharedSessionCommitment
from pllm.runtime.shared_sustained import NetworkSustainedFeedback, SustainedFeedbackPlan
from pllm.runtime.shared_wide import prepare_wide_steps

from .shared_layer_probe import _PreparedSharedSteps, execute_shared_steps
from .shared_sustained_probe import measure_sustained_arm, sustained_fixture, sustained_oracle

_CAPS = dict(opened_elements=16_384, key_bytes=2 << 20, body_bytes=8 << 20)


def _fixture(decisions: int, method: str):
    plan, prompt = sustained_fixture(
        decisions=decisions, lookahead=True, reciprocal_method=method, score_method="zero_square",
    )
    layers = tuple(replace(layer, reuse_attention=True) for layer in plan.feedback.layers)
    return replace(plan, feedback=replace(plan.feedback, layers=layers)), prompt


def indexed_sustained_schedule(plan: SustainedFeedbackPlan):
    """Extract typed slots from the attention schedule and separate them from products.

    The legacy layer schedule returns only floors and products. Until it exposes
    a third operation type, it carries the indexed operation ID as a placeholder.
    """
    stages, indexed = [], []
    for step, (floors, core) in enumerate(plan.schedule(), 1):
        stop = step * plan.step_width
        tables = tuple(
            op.indexed
            for i, layer in enumerate(plan.feedback.layers)
            for op in layer.attention.operations(
                f"layer{i}", batch=plan.step_width, query_tokens=plan.step_width, key_tokens=stop,
                hidden_bound=layer.bounds[0], reuse_attention=plan.lookahead and layer.reuse_attention,
            )
            if op.indexed is not None
        )
        slots, carries = exact_probe_schedule(floors, "hybrid_tree")
        for table in tables:
            if core.pop(table.operation_id, None) != table.shape:
                raise SharedMPCError("indexed slot differs from layer schedule")
            if table.operation_id in carries or any(
                table.operation_id in (
                    slot.operation_id, f"{slot.operation_id}.bit",
                    f"{slot.operation_id}.wide.bits", f"{slot.operation_id}.wide.compose",
                ) for slot in slots
            ):
                raise SharedMPCError("indexed slot collides with a floor or carry operation")
        stages.append((slots, core))
        indexed.append(tables)
    graph = json.dumps(["sustained-feedback.v1", asdict(plan), "compact"],
                       sort_keys=True, default=np.ndarray.tolist)
    schedule = IndexedLookupSchedule(hashlib.sha256(graph.encode()).hexdigest(), tuple(indexed))
    return tuple(stages), schedule


def _cost(stages, schedule):
    tables = tuple(slot for step in schedule.stages for slot in step)
    floors = sum(prod(slot.shape) for step, _ in stages for slot in step)
    indices = sum(slot.elements for slot in tables)
    return dict(
        floor_elements=floors, indexed_elements=indices, combined_opening_elements=floors + indices,
        indexed_table_bytes_per_party=sum(slot.key_bytes for slot in tables),
        indexed_material_bytes_per_party=sum(slot.body_bytes for slot in tables),
    )


def _prepare(plan, prompt, native_threads):
    began = perf_counter()
    stages, schedule = indexed_sustained_schedule(plan)
    schedule_seconds = perf_counter() - began
    opens, keys, body = schedule.residual_budget(**_CAPS)
    if _cost(stages, schedule)["combined_opening_elements"] > _CAPS["opened_elements"]:
        raise SharedMPCError("indexed session exceeds aggregate opening budget")
    with native_point_preparation(threads=native_threads):
        mixed = prepare_wide_steps(
            uuid4().hex, schedule.graph_digest, stages, compact_comparisons=True,
            opened_element_budget=opens, max_key_bytes_per_party=keys, max_material_body_bytes_per_party=body,
        )
    admission = mixed.admission
    indexed = ()
    try:
        indexed = tuple(IndexedPartyInventory(admission, i, schedule) for i in (0, 1))
        count = sum(len(step) for step in schedule.stages)
        fingerprints = tuple(hashlib.sha256(role.encode()).hexdigest() for role in ("anchor", "worker"))
        commitment = SharedSessionCommitment(
            admission.session_id, "shared-layer-probe", schedule.graph_digest, schedule.graph_digest,
            schedule.graph_digest, fingerprints, mixed.dependent_duplex_rounds + count, admission.schedule_digest,
        )
        steps = []
        for stage, wide in zip(schedule.stages, mixed.steps, strict=True):
            began = perf_counter()
            for slot in stage:
                issue_indexed_slot(slot, indexed)
            indexed_seconds = perf_counter() - began
            material = asdict(wide.material)
            elements = sum(slot.elements for slot in stage)
            key_bytes = sum(slot.key_bytes for slot in stage)
            body_bytes = sum(slot.body_bytes for slot in stage)
            material.update(
                floor_masks=material["masks"], indexed_elements=elements,
                # The common runner checks value-opening elements via this legacy counter.
                masks=material["masks"] + elements,
                key_bytes=material["key_bytes"] + key_bytes, body_bytes=material["body_bytes"] + body_bytes,
                indexed_table_bytes=key_bytes, indexed_material_bytes=body_bytes,
                direct_floors=wide.direct_floors, direct_table_bytes=wide.direct_table_bytes,
                compact_key_bytes=wide.compact_key_bytes, packed_point_key_bytes=wide.packed_point_key_bytes,
                expanded_prefix_bytes=wide.expanded_prefix_bytes,
            )
            steps.append(dict(
                local_preparation_seconds=wide.seconds + indexed_seconds,
                indexed_material_seconds=indexed_seconds, material_per_party=material,
                lookup_comparisons=0, inventory_entries=wide.entries + len(stage),
                dependent_duplex_rounds=wide.rounds + len(stage),
            ))
        for base, extension in zip(mixed.inventories, indexed, strict=True):
            extension.seal()
            base._bind_indexed(extension)
        for metric, expected in (
            ("key_bytes", admission.per_party_key_bytes + _CAPS["key_bytes"] - keys),
            ("body_bytes", admission.per_party_material_body_bytes + _CAPS["body_bytes"] - body),
            ("masks", admission.total_opened_elements + _CAPS["opened_elements"] - opens),
        ):
            if sum(step["material_per_party"][metric] for step in steps) != expected:
                raise SharedMPCError("issued indexed session material differs from admission")
        steps[0]["local_preparation_seconds"] += schedule_seconds
        inputs = [mixed.dealer.split(prompt, "prompt", scale=plan.feedback.layers[0].attention.scale)]
        inputs.extend((None, None) for _ in steps[1:])
        return _PreparedSharedSteps(
            commitment, mixed.inventory_entries_per_party + count, "compact", native_threads,
            steps, (mixed.inventories, inputs),
        ), schedule_seconds
    except BaseException:
        for inventory in (*mixed.inventories, *indexed):
            inventory.cancel()
        raise


async def measure_indexed_sustained_arm(link, plan, prompt, *, native_threads):
    prepared, schedule_seconds = _prepare(plan, prompt, native_threads)
    runners = []

    async def execute(parties, index, inputs):
        if index == 0:
            runners.extend(NetworkSustainedFeedback(party, plan) for party in parties)
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(runner.run(share)) for runner, share in zip(runners, inputs, strict=True)]
        return tuple(task.result() for task in tasks)

    def verify(index, results):
        start, stop = index * plan.step_width, (index + 1) * plan.step_width
        tokens = reconstruct(*results).view(np.int64)[0]
        np.testing.assert_array_equal(tokens, [token for token, _ in expected[start:stop]])
        cache = [reconstruct(a, b).view(np.int64) for a, b in
                 zip(*(runner.cache_tensors() for runner in runners), strict=True)]
        digests = []
        for count in range(start + 1, stop + 1):
            digest = hashlib.sha256()
            for tensor, reference in zip(cache, expected[count - 1][1], strict=True):
                prefix = tensor[:, :, :count]
                np.testing.assert_array_equal(prefix, reference)
                digest.update(prefix.astype("<i8").tobytes())
            digests.append(digest.hexdigest())
        if any(runner.position != stop or runner.projected_rows != (3 * (index + 1),) * len(plan.feedback.layers)
               for runner in runners):
            raise SharedMPCError("indexed projection differs from sustained schedule")
        return dict(start=start, stop=stop, tokens=tokens.tolist(), kv_sha256_by_decision=digests,
                    kv_words=sum(tensor.size for tensor in cache))

    try:
        expected = sustained_oracle(plan, prompt)
        metrics = await execute_shared_steps(link, prepared, execute, verify)
    finally:
        prepared.cancel()
        for runner in runners:
            runner.cancel()
    steps = metrics["steps"]
    online = sum(step["online_seconds"] for step in steps)
    preparation = sum(step["local_preparation_seconds"] for step in steps)
    material = [step["material_per_party"] for step in steps]
    return dict(
        reciprocal_method="indexed", truncation="compact", decisions=plan.decisions,
        tokens=[token for step in steps for token in step["tokens"]],
        kv_sha256_by_decision=[digest for step in steps for digest in step["kv_sha256_by_decision"]],
        dependent_duplex_rounds=sum(step["dependent_duplex_rounds"] for step in steps),
        directed_tcp_bytes=[sum(step["directed_tcp_bytes"][i] for step in steps) for i in (0, 1)],
        floor_elements=sum(m["floor_masks"] for m in material),
        indexed_elements=sum(m["indexed_elements"] for m in material),
        indexed_table_bytes_per_party=sum(m["indexed_table_bytes"] for m in material),
        indexed_material_bytes_per_party=sum(m["indexed_material_bytes"] for m in material),
        key_bytes_per_party=sum(m["key_bytes"] for m in material),
        material_body_bytes_per_party=sum(m["body_bytes"] for m in material),
        public_schedule_seconds=schedule_seconds, local_preparation_seconds=preparation, online_seconds=online,
        online_decisions_per_second=plan.decisions / online,
        prep_plus_online_decisions_per_second=plan.decisions / (preparation + online), **metrics,
    )


def quote_indexed_32() -> dict:
    lookup, _ = _fixture(32, "lookup")
    indexed, _ = _fixture(32, "indexed")
    stages, schedule = indexed_sustained_schedule(indexed)
    lookup_floors = [(name, shape) for floors, _ in lookup.schedule() for name, shape, _ in floors]
    cost = _cost(stages, schedule)
    if cost["combined_opening_elements"] <= _CAPS["opened_elements"]:
        raise SharedMPCError("32-decision quote no longer establishes an opening-budget refusal")
    return dict(
        decisions=32, limits=_CAPS.copy(), **cost,
        threshold_floor_elements=sum(prod(shape) for name, shape in lookup_floors if name.endswith(".inverse_lookup")),
        lookup_floor_elements=sum(prod(shape) for _, shape in lookup_floors),
        preflight="aggregate opening budget exceeded",
    )


async def run_shared_indexed_probe(*, decisions: int = 16, rtt_ms: int = 30, native_threads: int = 4) -> dict:
    integer(rtt_ms, "rtt_ms", minimum=1, maximum=100)
    integer(native_threads, "native_threads", minimum=1, maximum=8)
    if decisions not in (2, 16):
        raise ValueError("indexed measurements support 2 or 16 decisions")
    link = LinkConditions(latency_ms=rtt_ms / 2)
    baseline, prompt = _fixture(decisions, "lookup")
    indexed, _ = _fixture(decisions, "indexed")
    arms = [
        dict(reciprocal_method="lookup", **await measure_sustained_arm(
            link, baseline, prompt, truncation=truncation, native_threads=native_threads,
        ))
        for truncation in ("budgeted", "compact")
    ]
    arms.append(await measure_indexed_sustained_arm(link, indexed, prompt, native_threads=native_threads))
    if any(arm[k] != arms[0][k] for arm in arms[1:] for k in ("tokens", "kv_sha256_by_decision")):
        raise SharedMPCError("indexed reciprocal differs from the matched lookup controls")
    return dict(
        schema="pllm.shared_indexed_probe.v1", rtt_ms=rtt_ms, conditions=BENCHMARK_WAN.to_spec(),
        score_method="zero_square", reuse_attention=True, arms=arms, quote_32=quote_indexed_32(),
    )
