"""Local SDK packet sizes and offline expansion for generated decoder schedules."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict
from hashlib import sha256
from math import prod
from statistics import median
from time import perf_counter

import numpy as np

from pllm.runtime.shared_compact_prep import CompactPreparationDealer, CompactPrepFormat
from pllm.runtime.shared_mpc import ExactSessionAdmission, ExactSessionSlot
from pllm.runtime.shared_norm_probe import exact_probe_schedule
from pllm.runtime.shared_party import LocalPreprocessingInventory

from .shared_feedback_probe import _feedback_fixture
from .shared_layer_probe import _fixture


def check_compact_preparation(
    inventories: Sequence[LocalPreprocessingInventory],
    admission: ExactSessionAdmission,
    triples: Mapping[str, tuple[int, ...]],
) -> dict[str, int]:
    """Trusted harness only: consume and reconstruct lane correlations across holders."""
    masks = comparisons = products = 0
    for slot in admission.slots:
        fss = slot.method != "beaver"
        left, right = (
            (inventory.take_fss_truncation if fss else inventory.take_exact_truncation)(
                admission.session_id, slot.operation_id, slot.shape, party, slot.bits,
            )
            for party, inventory in enumerate(inventories)
        )
        value = left.value + right.value
        np.testing.assert_array_equal(left.shifted + right.shifted, value >> slot.bits)
        np.testing.assert_array_equal(left.sign_bit_share + right.sign_bit_share, value >> 63)
        if fss:
            bits = slot.low_bits or slot.bits
            low = value & np.uint64((1 << bits) - 1)
            np.testing.assert_array_equal(
                left.xor_mask_share ^ right.xor_mask_share, left.ring_mask_share + right.ring_mask_share,
            )
            for index, (point, a, b) in enumerate(zip(
                low.flat, left.comparison_keys, right.comparison_keys, strict=True,
            )):
                query = max(0, int(point) - 1) if index % 3 == 0 else int(point)
                if index % 3 == 2:
                    query = (1 << bits) - 1
                if a.less_than_share(query) ^ b.less_than_share(query) != int(query < point):
                    raise AssertionError("expanded compact preparation comparison differs from exact borrow")
                comparisons += 1
            bit_shares = left.high_bit_shares + right.high_bit_shares
        else:
            bits = 0
            bit_shares = left.low_bit_shares + right.low_bit_shares
        for bit in range(bits, slot.bits):
            np.testing.assert_array_equal(bit_shares[..., bit - bits], (value >> bit) & 1)
        masks += value.size
    for name, shape in triples.items():
        left, right = (inventory.take_multiplication(
            admission.session_id, name, shape, party,
        ) for party, inventory in enumerate(inventories))
        np.testing.assert_array_equal(left.c + right.c, (left.a + right.a) * (left.b + right.b))
        products += left.c.size
    if any(inventory.remaining for inventory in inventories):
        raise AssertionError("unconsumed compact preparation inventory")
    return dict(mask_lanes=masks, comparison_outputs=comparisons, triple_lanes=products)


def _sample(graph_digest, slots, triples, encoding, staged):
    began = perf_counter()
    dealer = CompactPreparationDealer(graph_digest, slots, triples)
    packets = dealer.issue(encoding)
    issuance_seconds = perf_counter() - began
    inventories = []
    try:
        encoded = [dict(**asdict(p.encoded), encoded_bytes=p.retained_body_bytes) for p in packets]
        if any(p.encoded.encoded_bytes != row["encoded_bytes"] for p, row in zip(packets, encoded, strict=True)):
            raise AssertionError("compact preparation byte accounting differs from packet")
        ready, expansion_seconds, stage_seconds = [], [], []
        began = perf_counter()
        for party, packet in enumerate(packets):
            stage_start = perf_counter()
            packet.stage(dealer.admission.session_id, party)
            stage_seconds.append(perf_counter() - stage_start)
            if not staged:
                expand_start = perf_counter()
                ready.append(packet.prepare_offline())
                expansion_seconds.append(perf_counter() - expand_start)
        before_barrier = [p.retained_body_bytes for p in packets]
        if staged:
            for packet in packets:
                expand_start = perf_counter()
                ready.append(packet.prepare_offline())
                expansion_seconds.append(perf_counter() - expand_start)
        delivery_to_ready_seconds = perf_counter() - began
        ready_rows = [dict(**asdict(r), body_bytes=r.body_bytes) for r in ready]
        if [p.retained_body_bytes for p in packets] != [row["body_bytes"] for row in ready_rows]:
            raise AssertionError("compact preparation retained body accounting differs at READY")
        for packet in packets:
            inventories.append(packet.take_inventory())
        checked = check_compact_preparation(inventories, dealer.admission, triples)
        return dict(
            per_holder_encoded=encoded,
            per_holder_retained_before_offline_barrier_bytes=before_barrier,
            per_holder_ready=ready_rows,
            checked_per_sample=checked,
            dealer_issue_seconds=issuance_seconds,
            delivery_to_ready_seconds=delivery_to_ready_seconds,
            per_holder_stage_seconds=stage_seconds,
            per_holder_expand_seconds=expansion_seconds,
            combined_expand_seconds=sum(expansion_seconds),
            issue_plus_ready_seconds=issuance_seconds + delivery_to_ready_seconds,
        )
    finally:
        for inventory in inventories:
            inventory.cancel()
        for packet in packets:
            packet.cancel()


def measure_compact_preparation(
    label: str, slots: Sequence[ExactSessionSlot], triples: Mapping[str, tuple[int, ...]],
    *, repeats: int,
) -> dict:
    """Compare packet geometry and local CPU wall time with fresh deals in every arm."""
    if type(repeats) is not int or not 1 <= repeats <= 21:
        raise ValueError("compact preparation repeats must be an integer in 1..21")
    arms = (
        ("dense_eager", CompactPrepFormat(), False),
        ("packed_eager", CompactPrepFormat(packed_controls=True), False),
        ("seeded_packed_eager", CompactPrepFormat(seeded=True, packed_controls=True), False),
        ("seeded_packed_staged", CompactPrepFormat(seeded=True, packed_controls=True), True),
    )
    graph = sha256(label.encode()).hexdigest()
    samples = {name: [] for name, _, _ in arms}
    for index in range(repeats):
        for name, encoding, staged in reversed(arms) if index % 2 else arms:
            samples[name].append(_sample(graph, slots, triples, encoding, staged))
    results, delivery_estimates = {}, {}
    static_fields = (
        "per_holder_encoded", "per_holder_retained_before_offline_barrier_bytes", "per_holder_ready",
        "checked_per_sample",
    )
    for name, runs in samples.items():
        geometry = {key: runs[0][key] for key in static_fields}
        if any(run[key] != geometry[key] for key in static_fields for run in runs):
            raise AssertionError("compact preparation sample layout changed between fresh deals")
        timings = {
            key: [run[key] for run in runs]
            for key in runs[0] if key not in static_fields
        }
        medians = {
            key: [median(column) for column in zip(*values, strict=True)]
            if key.startswith("per_holder_") else median(values)
            for key, values in timings.items()
        }
        total = sum(row["encoded_bytes"] for row in geometry["per_holder_encoded"])
        results[name] = dict(
            **geometry, total_encoded_bytes=total, local_median_seconds=medians,
        )
        delivery_estimates[name] = 8 * total / 40_000_000
    dense = results["dense_eager"]
    if any(
        arm[key] != dense[key] for arm in results.values()
        for key in ("per_holder_ready", "checked_per_sample")
    ):
        raise AssertionError("compact preparation arms disagree on expanded work")
    mask_lanes = sum(prod(slot.shape) for slot in slots)
    fss_lanes = [prod(slot.shape) for slot in slots if slot.method != "beaver"]
    triple_lanes = sum(map(prod, triples.values()))
    return dict(
        workload=label,
        local_measurements=results,
        ideal_delivery_seconds_at_shared_40_mbps_dealer_upload=delivery_estimates,
        online_schedule_estimates=dict(
            duplex_exchanges=len(slots) + len(fss_lanes) + len(triples),
            total_peer_body_bytes=2 * (
                8 * mask_lanes + 16 * triple_lanes + sum((lanes + 7) // 8 for lanes in fss_lanes)
            ),
        ),
    )


def run_shared_compact_prep_probe(*, repeats: int) -> dict:
    """Use existing reduced-round layer and feedback schedules; run no online model."""
    layer, _ = _fixture(True, reduced_attention=True, staircase_norm=True)
    feedback, _ = _feedback_fixture(reduced_rounds=True)
    prefill_floors, prefill_products = layer.schedule("layer", 0, 3)
    decode_floors, decode_products = layer.schedule("layer", 3, 4)
    workloads = (
        ("layer_prefill_decode", (prefill_floors + decode_floors, prefill_products | decode_products)),
        ("feedback_serial", feedback.schedule(False)),
        ("feedback_lookahead", feedback.schedule(True)),
    )
    results = []
    for label, (floors, core) in workloads:
        slots, carries = exact_probe_schedule(floors, "hybrid_tree")
        results.append(measure_compact_preparation(label, slots, core | carries, repeats=repeats))
    return dict(
        schema="pllm.shared_compact_prep_probe.v1",
        scope="local generated width-four exact hybrid-tree preparation; no transport or online execution",
        storage_scope="encoded packet and logical ready bodies; excludes Python objects, allocator and peak RSS",
        delivery_estimate="ideal serialization only, shared 40 Mbps dealer upload, 100 Mbps down per holder",
        online_estimate="scheduled exchanges and opening bodies only; unchanged by all formats",
        repeats=repeats,
        workloads=results,
    )
