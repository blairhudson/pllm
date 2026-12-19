"""Bounded in-process measurements for exact-share arithmetic RMSNorm."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
from dataclasses import dataclass
from time import perf_counter
from typing import Literal
from uuid import uuid4

import numpy as np

from .shared_carry import carry_tree_schedule
from .shared_contraction import MatrixProduct, issue_matrix_triples
from .shared_mpc import (
    ExactSessionSlot,
    ExactTruncationMaskShare,
    PartyRuntime,
    PreprocessingBurnLedger,
    ReferenceDealer,
    SharedMPCError,
    reconstruct,
)
from .shared_norm import NetworkSharedRMSNorm, RMSNormApproximation
from .shared_party import LocalPreprocessingInventory, SharedComputeParty
from .shared_session import SharedPeerConnection, SharedSessionCommitment, SharedSessionState

Truncation = Literal["beaver", "fss", "hybrid", "hybrid_tree"]


def party_truncation(method: Truncation) -> str:
    """Select the party kernel matching the probe's exact schedule."""
    return {
        "beaver": "exact", "fss": "fss", "hybrid": "fss_lowbits_exact_highbits",
        "hybrid_tree": "fss_lowbits_tree_highbits",
    }[method]


@dataclass(frozen=True, slots=True)
class NormProbeResult:
    width: int
    rows: int
    scale: int
    epsilon: float
    signed_input_bound: int
    minimum_statistic: int
    maximum_statistic: int
    inverse: str
    truncation: Truncation
    shift_widths: tuple[int, ...]
    shift_methods: tuple[str, ...]
    exact_matches: int
    max_abs_error: float
    rmse: float
    material_entries_per_party: int
    core_triples_per_party: int
    carry_triples_per_party: int
    truncation_masks_per_party: int
    fss_keys_per_party: int
    fss_key_bytes_per_party: int
    material_body_bytes_per_party: int
    dependent_rounds: int
    online_peer_bytes_both_directions: int
    handshake_bytes_both_directions: int
    preparation_seconds: float
    online_seconds: float


@dataclass(slots=True)
class _IssuedMaterial:
    body_bytes: int = 0
    masks: int = 0
    fss_keys: int = 0
    key_bytes: int = 0
    core_triples: int = 0
    carry_triples: int = 0
    matrix_work_elements: int = 0
    matrix_opening_words: int = 0


class _LocalSocket:
    def __init__(self, incoming: asyncio.Queue[bytes], outgoing: asyncio.Queue[bytes]):
        self.incoming = incoming
        self.outgoing = outgoing
        self.uploaded_bytes = 0

    async def send(self, payload: bytes) -> None:
        await self.outgoing.put(payload)
        self.uploaded_bytes += len(payload)

    async def recv(self, maximum_bytes: int) -> bytes:
        payload = await self.incoming.get()
        if len(payload) > maximum_bytes:
            raise SharedMPCError("local RMSNorm probe frame exceeded transport limit")
        return payload

    async def close(self) -> None:
        pass


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def norm_oracle(
    rows: np.ndarray, config: RMSNormApproximation, refine: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Independent unbounded-integer floors and real RMSNorm on encoded inputs."""
    scale = config.scale
    width = rows.shape[-1]
    mean_denominator = scale * (1 << (width - 1).bit_length())
    coefficient, remainder = divmod(mean_denominator, width)
    coefficient += int(2 * remainder > width or (2 * remainder == width and coefficient % 2))
    integer_rows = []
    real_rows = []
    for row in rows.tolist():
        energy = sum(x**2 // scale for x in row)
        statistic = config.epsilon + energy * coefficient // mean_denominator
        inverse = config.intercept + statistic * config.slope // scale
        if refine:
            inverse_squared = inverse**2 // scale
            residual = 3 * scale - statistic * inverse_squared // scale
            inverse = inverse * residual // (2 * scale)
        integer_rows.append([((x * inverse) // scale) * int(g) // scale
                             for x, g in zip(row, config.weight, strict=True)])
        real_statistic = math.fsum((x / scale)**2 for x in row) / width + config.epsilon / scale
        real_rows.append([(x / scale) * (int(g) / scale) / math.sqrt(real_statistic)
                          for x, g in zip(row, config.weight, strict=True)])
    return np.asarray(integer_rows, dtype=np.int64), np.asarray(real_rows)


def exact_probe_schedule(schedule, truncation: Truncation):
    """Expand ordered signed floors into exact masks and one-use carry products."""
    slots = []
    carries = {}
    for name, dims, bits in schedule:
        if truncation == "fss" and bits > 10:
            raise SharedMPCError(f"pure FSS rejects {name}: shift {bits} exceeds 10 bits")
        if truncation in ("hybrid", "hybrid_tree"):
            slot = ExactSessionSlot(name, dims, bits, "fss" if bits <= 10 else truncation,
                                    0 if bits <= 10 else 8)
        else:
            slot = ExactSessionSlot(name, dims, bits, truncation)
        slots.append(slot)
        carries.update(_probe_carry_schedule(slot))
    return tuple(slots), carries


def _probe_carry_schedule(slot: ExactSessionSlot):
    if slot.method == "hybrid_tree":
        yield from carry_tree_schedule(slot.operation_id, slot.shape, slot.bits - slot.low_bits)
    else:
        start_bit = 1 if slot.method == "beaver" else slot.low_bits or slot.bits
        for bit in range(start_bit, slot.bits):
            yield f"{slot.operation_id}.carry.{bit}", slot.shape


def prepare_exact_probe(
    dealer: ReferenceDealer, inventories: tuple[LocalPreprocessingInventory, ...],
    slots: tuple[ExactSessionSlot, ...], core: dict[str, tuple[int, ...] | MatrixProduct],
    carries: dict[str, tuple[int, ...]],
) -> tuple[_IssuedMaterial, ...]:
    """Count issued array bodies and encoded keys as they enter party inventory."""
    if any(slot.method == "hybrid_tree" for slot in slots):
        expected_carries = dict(level for slot in slots for level in _probe_carry_schedule(slot))
        if expected_carries != carries or core.keys() & carries.keys():
            raise SharedMPCError("prepared tree carry schedule differs from exact slot")
    issued = (_IssuedMaterial(), _IssuedMaterial())
    for slot in slots:
        if slot.method == "beaver":
            pair = dealer.exact_truncation_masks(slot.shape, slot.operation_id, bits=slot.bits)
        else:
            pair = dealer.fss_truncation_masks(
                slot.shape, slot.operation_id, bits=slot.bits, low_bits=slot.low_bits or slot.bits,
                carry_tree=slot.method == "hybrid_tree",
            )
        for inventory, material, mask in zip(inventories, issued, pair, strict=True):
            material.masks += mask.value.size
            material.body_bytes += mask.value.nbytes + mask.shifted.nbytes + mask.sign_bit_share.nbytes
            if isinstance(mask, ExactTruncationMaskShare):
                inventory.add_exact_truncation(slot.operation_id, mask)
                material.body_bytes += mask.low_bit_shares.nbytes
            else:
                inventory.add_fss_truncation(slot.operation_id, mask)
                material.fss_keys += len(mask.comparison_keys)
                material.key_bytes += mask.key_bytes
                material.body_bytes += (mask.ring_mask_share.nbytes + mask.xor_mask_share.nbytes
                                        + mask.high_bit_shares.nbytes + mask.key_bytes)

    for operation, shape in (core | carries).items():
        if isinstance(shape, MatrixProduct):
            if operation in carries:
                raise SharedMPCError("matrix triple cannot be used for a floor carry")
            pair = issue_matrix_triples(dealer, operation, shape)
            for inventory, material, triple in zip(inventories, issued, pair, strict=True):
                inventory.add_triple(operation, triple)
                material.body_bytes += shape.body_bytes
                material.core_triples += shape.work_elements
                material.matrix_work_elements += shape.work_elements
                material.matrix_opening_words += shape.opening_shape[0]
            continue
        pair = dealer.multiplication_triples(shape, operation)
        for inventory, material, triple in zip(inventories, issued, pair, strict=True):
            inventory.add_triple(operation, triple)
            material.body_bytes += triple.a.nbytes + triple.b.nbytes + triple.c.nbytes
            if operation in core:
                material.core_triples += triple.a.size
            else:
                material.carry_triples += triple.a.size
    return issued


async def run_shared_norm_probe(
    encoded_rows: np.ndarray,
    approximation: RMSNormApproximation,
    *,
    signed_bound: int,
    truncation: Truncation,
    refine_inverse: bool,
    max_material_bytes_per_party: int = 8 * 1024 * 1024,
) -> NormProbeResult:
    """Exercise real party-local SDK kernels using a test dealer and local queues.

    Clear input certification and output reconstruction occur in this harness
    alone. Party execution trusts the signed bound; it does not prove it from
    arbitrary shares. No transport trust or production admission is implied.
    """
    rows = np.asarray(encoded_rows)
    if rows.dtype != np.int64 or rows.ndim != 2 or not (
        1 <= rows.shape[0] <= 4 and 1 <= rows.shape[1] <= 896
    ):
        raise SharedMPCError("RMSNorm probe requires 1–4 rows of 1–896 signed int64 lanes")
    if type(max_material_bytes_per_party) is not int or not (
        1 <= max_material_bytes_per_party <= 8 * 1024 * 1024
    ):
        raise SharedMPCError("RMSNorm probe material budget must be positive and at most 8 MiB")
    if truncation not in ("beaver", "fss", "hybrid", "hybrid_tree"):
        raise SharedMPCError("RMSNorm probe truncation method is unsupported")
    rows = rows.copy()
    shape = rows.shape
    schedule = approximation.exact_truncation_schedule(
        shape, signed_bound, prefix="norm", refine_inverse=refine_inverse,
    )
    if int(rows.min()) < -signed_bound or int(rows.max()) > signed_bound:
        raise SharedMPCError("RMSNorm probe inputs exceed declared signed bound")
    slots, carries = exact_probe_schedule(schedule, truncation)
    products = {"norm.square": shape, "norm.normalize": shape}
    if refine_inverse:
        products.update({f"norm.newton_{stage}": (shape[0], 1)
                         for stage in ("square", "statistic", "update")})
    core_products = sum(math.prod(dims) for dims in products.values())
    core_entries = len(products)
    core_body = 24 * core_products
    if core_body >= max_material_bytes_per_party:
        raise SharedMPCError("RMSNorm probe base products exhaust the material budget")

    manifest = json.dumps({
        "profile": "arithmetic-rmsnorm-probe-v1", "shape": shape,
        "scale": approximation.scale, "epsilon": approximation.epsilon,
        "intercept": approximation.intercept, "slope": approximation.slope,
        "minimum_statistic": approximation.minimum_statistic,
        "maximum_statistic": approximation.maximum_statistic,
        "sampled_relative_error_limit": approximation.maximum_sampled_relative_error,
        "weight": approximation.weight.tolist(), "bound": signed_bound,
        "refine_inverse": refine_inverse,
    }, sort_keys=True)
    graph_digest = _digest(manifest)
    session = uuid4().hex
    dealer = ReferenceDealer(session, opened_element_budget=16_384)
    admission = dealer.admit_exact_session(
        graph_digest, slots, max_key_bytes_per_party=2 * 1024 * 1024,
        max_material_body_bytes_per_party=max_material_bytes_per_party - core_body,
    )
    entries = core_entries + len(slots) + len(carries)
    online_rounds = core_entries + len(carries) + sum(
        1 if slot.method == "beaver" else 2 for slot in slots
    )
    inventories = tuple(LocalPreprocessingInventory(session, i, capacity=entries,
                                                    max_fss_key_bytes=2 * 1024 * 1024)
                        for i in (0, 1))
    queue0, queue1 = asyncio.Queue(maxsize=1), asyncio.Queue(maxsize=1)
    sockets = (_LocalSocket(queue0, queue1), _LocalSocket(queue1, queue0))
    fingerprints = (_digest("local-probe-holder-0"), _digest("local-probe-holder-1"))
    commitment = SharedSessionCommitment(
        session, "norm-probe", graph_digest, graph_digest, _digest(f"scale={approximation.scale}"),
        fingerprints, online_rounds, schedule_digest=admission.schedule_digest,
    )
    peers = tuple(SharedPeerConnection(
        SharedSessionState(commitment, party=i), sockets[i], max_payload_bytes=128 * 1024,
        authenticated_peer_fingerprint=fingerprints[1 - i], timeout_seconds=5,
    ) for i in (0, 1))
    try:
        start = perf_counter()
        issued = prepare_exact_probe(dealer, inventories, slots, products, carries)
        for inventory, material in zip(inventories, issued, strict=True):
            inventory.bind_exact_admission(admission)
            if (inventory.remaining != entries or material.masks != admission.total_opened_elements
                or material.key_bytes != admission.per_party_key_bytes
                or material.body_bytes != core_body + admission.per_party_material_body_bytes):
                raise SharedMPCError("issued RMSNorm material differs from admitted schedule")
        if issued[0] != issued[1]:
            raise SharedMPCError("issued RMSNorm material differs across parties")
        material = issued[0]
        inputs = dealer.split(rows, "norm.input", scale=approximation.scale)
        preparation_seconds = perf_counter() - start
        method = party_truncation(truncation)
        max_opening_elements = max(math.prod(dims) for dims in (shape, *carries.values()))
        parties = tuple(SharedComputeParty(
            PartyRuntime(session, i, burn_ledger=PreprocessingBurnLedger(capacity=entries)),
            peers[i], inventories[i], max_opening_elements=max_opening_elements, truncation=method,
        ) for i in (0, 1))
        start = perf_counter()
        async with asyncio.TaskGroup() as tasks:
            executions = [tasks.create_task(NetworkSharedRMSNorm(
                party, approximation, prefix="norm", refine_inverse=refine_inverse,
            ).run(inputs[i], signed_bound=signed_bound)) for i, party in enumerate(parties)]
        online_seconds = perf_counter() - start
        if any(inventory.remaining for inventory in inventories):
            raise SharedMPCError("RMSNorm probe left unused online material")
        if any(peer.stats.sent_frames != online_rounds or peer.stats.received_frames != online_rounds
               for peer in peers):
            raise SharedMPCError("RMSNorm probe exchanges differ from planned rounds")
        for party in parties:
            stats = party.runtime.stats
            if (
                stats.multiplication_rounds != len(products) + len(carries)
                or stats.opened_elements != material.masks + 2 * (
                    material.core_triples + material.carry_triples
                )
            ):
                raise SharedMPCError("RMSNorm probe ring openings differ from issued material")

        actual = reconstruct(*(task.result() for task in executions)).view(np.int64)
        expected, real = norm_oracle(rows, approximation, refine_inverse)
        if not np.array_equal(actual, expected):
            raise SharedMPCError("protected RMSNorm differs from exact integer oracle")
        delta = actual.astype(float) / approximation.scale - real
        peer_bytes = sum(peer.stats.uploaded_bytes for peer in peers)
        if peer_bytes != sum(peer.stats.downloaded_bytes for peer in peers):
            raise SharedMPCError("RMSNorm probe peer byte counters disagree")
        return NormProbeResult(
            width=shape[1], rows=shape[0], scale=approximation.scale,
            epsilon=approximation.epsilon / approximation.scale,
            signed_input_bound=signed_bound, minimum_statistic=approximation.minimum_statistic,
            maximum_statistic=approximation.maximum_statistic,
            inverse="newton-1" if refine_inverse else "tangent",
            truncation=truncation, shift_widths=tuple(slot.bits for slot in slots),
            shift_methods=tuple(slot.method for slot in slots), exact_matches=actual.size,
            max_abs_error=float(np.max(np.abs(delta))), rmse=float(np.sqrt(np.mean(delta**2))),
            material_entries_per_party=entries, core_triples_per_party=material.core_triples,
            carry_triples_per_party=material.carry_triples,
            truncation_masks_per_party=material.masks, fss_keys_per_party=material.fss_keys,
            fss_key_bytes_per_party=material.key_bytes, material_body_bytes_per_party=material.body_bytes,
            dependent_rounds=peers[0].stats.sent_frames, online_peer_bytes_both_directions=peer_bytes,
            handshake_bytes_both_directions=sum(socket.uploaded_bytes for socket in sockets) - peer_bytes,
            preparation_seconds=preparation_seconds, online_seconds=online_seconds,
        )
    finally:
        for inventory in inventories:
            inventory.cancel()
        for peer in peers:
            await peer.close()
