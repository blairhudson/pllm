from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import Sequence, overload

import numpy as np

from .shared_carry import carry_tree_schedule
from .shared_contraction import MatrixProduct, MatrixTripleShare
from .shared_dpf import DpfReferenceError, pack_bit_shares, unpack_bit_shares
from .shared_dpf_native import prepare_point_keys
from .shared_indexed import IndexedLookup, IndexedPartyInventory
from .shared_score_fusion import ScoreFusionInventory, ScoreFusionParty
from .shared_mlp import (
    CARRY_GATE_FUSION, FoldedProductLookup, NetworkGateFusion, SharedMLPBounds, SharedMLPWeights, _network_gate_plan,
    batched_linearized_projection,
)
from .shared_mpc import (
    BeaverTripleShare,
    ExactSessionAdmission,
    ExactTruncationMaskShare,
    FssTruncationMaskShare,
    OpeningFrame,
    PartyRuntime,
    PreprocessingSource,
    PublicQuantizedMatrix,
    SharedMPCError,
    SharedTensor,
    TruncationMaskShare,
    ValueOpeningFrame,
    ring_opening_payload_bytes,
)
from .shared_projection_reuse import GateProjectionReuse
from .shared_round_schedule import ScheduledOpeningPeer
from .shared_session import SessionStatus, SharedPeerConnection


class LocalPreprocessingInventory(PreprocessingSource):
    """One party's opaque, one-use preprocessing shares."""

    def __init__(
        self, session_id: str, party: int, *, capacity: int,
        max_fss_key_bytes: int = 256 * 1024 * 1024,
    ) -> None:
        if party not in (0, 1) or capacity <= 0 or type(max_fss_key_bytes) is not int or max_fss_key_bytes <= 0:
            raise ValueError("invalid preprocessing inventory configuration")
        self.session_id = session_id
        self.party = party
        self.capacity = capacity
        self._triples: dict[str, BeaverTripleShare | MatrixTripleShare] = {}
        self._masks: dict[str, TruncationMaskShare] = {}
        self._exact_masks: dict[str, ExactTruncationMaskShare] = {}
        self._fss_masks: dict[str, FssTruncationMaskShare] = {}
        self._fss_key_bytes = 0
        self._max_fss_key_bytes = max_fss_key_bytes
        self._cancelled = False
        self.exact_admission: ExactSessionAdmission | None = None
        self.indexed: IndexedPartyInventory | None = None
        self.fusion: ScoreFusionInventory | None = None
        self._tree_slots: set[str] = set()

    def _bind_indexed(self, indexed: IndexedPartyInventory) -> None:
        admission = self.exact_admission
        if (
            self._cancelled or self.indexed is not None or admission is None
            or (indexed.session_id, indexed.party) != (self.session_id, self.party)
            or indexed.graph_digest != admission.graph_digest or indexed.schedule_digest != admission.schedule_digest
        ):
            raise SharedMPCError("indexed lookup material does not match party admission")
        self.capacity += indexed.remaining
        self.indexed = indexed

    def _bind_fusion(self, fusion: ScoreFusionInventory) -> None:
        admission = self.exact_admission
        if (
            self._cancelled or self.fusion is not None or admission is None
            or (fusion.session_id, fusion.party) != (self.session_id, self.party)
            or (fusion.graph_digest, fusion.schedule_digest) != (admission.graph_digest, admission.schedule_digest)
        ):
            raise SharedMPCError("score fusion material does not match party admission")
        self.capacity += fusion.remaining
        self.fusion = fusion

    def add_triple(self, operation_id: str, triple: BeaverTripleShare | MatrixTripleShare) -> None:
        self._require_space(operation_id)
        if triple.session_id != self.session_id or triple.party != self.party:
            raise SharedMPCError("preprocessing triple belongs to another party or session")
        if isinstance(triple, MatrixTripleShare) and triple.triple_id != operation_id:
            raise SharedMPCError("matrix triple differs from its operation ID")
        self._triples[operation_id] = triple

    def add_truncation(self, operation_id: str, mask: TruncationMaskShare) -> None:
        self._require_space(operation_id)
        if mask.session_id != self.session_id or mask.party != self.party:
            raise SharedMPCError("truncation mask belongs to another party or session")
        self._masks[operation_id] = mask

    def add_exact_truncation(self, operation_id: str, mask: ExactTruncationMaskShare) -> None:
        self._require_space(operation_id)
        if mask.session_id != self.session_id or mask.party != self.party:
            raise SharedMPCError("exact truncation mask belongs to another party or session")
        self._exact_masks[operation_id] = mask

    def add_fss_truncation(self, operation_id: str, mask: FssTruncationMaskShare) -> None:
        self._require_space(operation_id)
        if mask.session_id != self.session_id or mask.party != self.party or mask.mask_id != operation_id:
            raise SharedMPCError("FSS truncation mask belongs to another party or session")
        if self._fss_key_bytes + mask.key_bytes > self._max_fss_key_bytes:
            raise SharedMPCError("FSS preprocessing key budget exceeded")
        try:
            prepare_point_keys(mask.comparison_keys)
        except DpfReferenceError:
            for key in mask.comparison_keys:
                key.cancel()
            raise SharedMPCError("FSS key expansion failed") from None
        self._fss_masks[operation_id] = mask
        self._fss_key_bytes += mask.key_bytes

    def bind_exact_admission(self, admission: ExactSessionAdmission) -> None:
        if (
            self._cancelled or self.exact_admission is not None
            or admission.session_id != self.session_id
            or set(self._exact_masks) | set(self._fss_masks)
            != {slot.operation_id for slot in admission.slots}
            or self._masks
        ):
            raise SharedMPCError("exact session material does not match admission")
        tree_slots = set()
        for slot in admission.slots:
            if slot.method in ("fss", "hybrid", "hybrid_tree"):
                mask = self._fss_masks.get(slot.operation_id)
                if mask is None or mask.comparison_bits != (
                    slot.bits if slot.method == "fss" else slot.low_bits
                ):
                    raise SharedMPCError("FSS comparison width differs from session admission")
                tree = slot.method == "hybrid_tree"
                self._preflight_fss_material(slot.operation_id, slot.shape, slot.bits, tree=tree)
                if tree:
                    tree_slots.add(slot.operation_id)
            else:
                self.preflight_exact_truncation(
                    self.session_id, slot.operation_id, slot.shape, self.party, slot.bits,
                )
        self._tree_slots = tree_slots
        self.exact_admission = admission

    def preflight_fss_truncation(
        self,
        session_id: str,
        operation_id: str,
        shape: Sequence[int],
        party: int,
        bits: int,
    ) -> None:
        self._require_identity(session_id, party)
        if self._cancelled:
            raise SharedMPCError("preprocessing inventory was cancelled")
        self._preflight_fss_material(operation_id, tuple(shape), bits, tree=operation_id in self._tree_slots)

    def _preflight_fss_material(
        self, operation_id: str, shape: tuple[int, ...], bits: int, *, tree: bool,
    ) -> None:
        mask = self._fss_masks.get(operation_id)
        if (
            mask is None or mask.value.shape != shape or mask.bits != bits
            or any(key.expanded_bytes == 0 for key in mask.comparison_keys)
        ):
            raise SharedMPCError("FSS truncation comparison material is incomplete")
        carries = (
            carry_tree_schedule(operation_id, shape, bits - mask.comparison_bits) if tree
            else ((f"{operation_id}.carry.{bit}", shape) for bit in range(mask.comparison_bits, bits))
        )
        for name, carry_shape in carries:
            triple = self._triples.get(name)
            if triple is None or triple.shape != carry_shape or (tree and triple.triple_id != name):
                raise SharedMPCError("FSS high-bit carry material is incomplete")

    def take_fss_truncation(
        self,
        session_id: str,
        operation_id: str,
        shape: Sequence[int],
        party: int,
        bits: int,
    ) -> FssTruncationMaskShare:
        self.preflight_fss_truncation(session_id, operation_id, shape, party, bits)
        mask = self._fss_masks.pop(operation_id)
        self._fss_key_bytes -= mask.key_bytes
        return mask

    def preflight_matrix_multiplication(
        self, session_id: str, operation_id: str, spec: MatrixProduct, party: int,
    ) -> None:
        self._require_identity(session_id, party)
        self.require_active()
        self._check_matrix_triple(operation_id, spec, self._triples.get(operation_id))

    def _check_matrix_triple(
        self, operation_id: str, spec: MatrixProduct, triple: BeaverTripleShare | MatrixTripleShare | None,
    ) -> MatrixTripleShare:
        if not isinstance(triple, MatrixTripleShare) or (
            triple.session_id, triple.triple_id, triple.party, triple.spec
        ) != (self.session_id, operation_id, self.party, spec):
            raise SharedMPCError("matching matrix triple is unavailable or consumed")
        return triple

    @overload
    def take_multiplication(
        self, session_id: str, operation_id: str, shape: Sequence[int], party: int,
    ) -> BeaverTripleShare: ...

    @overload
    def take_multiplication(
        self, session_id: str, operation_id: str, shape: MatrixProduct, party: int,
    ) -> MatrixTripleShare: ...

    def take_multiplication(
        self,
        session_id: str,
        operation_id: str,
        shape: Sequence[int] | MatrixProduct,
        party: int,
    ) -> BeaverTripleShare | MatrixTripleShare:
        self._require_identity(session_id, party)
        triple = self._triples.pop(operation_id, None)
        if isinstance(shape, MatrixProduct):
            return self._check_matrix_triple(operation_id, shape, triple)
        if triple is None:
            raise SharedMPCError("multiplication preprocessing is unavailable or consumed")
        if not isinstance(triple, BeaverTripleShare) or triple.shape != tuple(shape):
            raise SharedMPCError("multiplication preprocessing shape mismatch")
        return triple

    def take_truncation(
        self,
        session_id: str,
        operation_id: str,
        shape: Sequence[int],
        party: int,
        bits: int,
    ) -> TruncationMaskShare:
        self._require_identity(session_id, party)
        mask = self._masks.pop(operation_id, None)
        if mask is None:
            raise SharedMPCError("truncation preprocessing is unavailable or consumed")
        if mask.value.shape != tuple(shape) or mask.bits != bits:
            raise SharedMPCError("truncation preprocessing parameters mismatch")
        return mask

    def take_exact_truncation(
        self,
        session_id: str,
        operation_id: str,
        shape: Sequence[int],
        party: int,
        bits: int,
    ) -> ExactTruncationMaskShare:
        self._require_identity(session_id, party)
        if self._cancelled:
            raise SharedMPCError("preprocessing inventory was cancelled")
        mask = self._exact_masks.pop(operation_id, None)
        if mask is None:
            raise SharedMPCError("exact truncation preprocessing is unavailable or consumed")
        if mask.value.shape != tuple(shape) or mask.bits != bits:
            raise SharedMPCError("exact truncation preprocessing parameters mismatch")
        return mask

    def preflight_exact_truncation(
        self,
        session_id: str,
        operation_id: str,
        shape: Sequence[int],
        party: int,
        bits: int,
    ) -> None:
        self._require_identity(session_id, party)
        if self._cancelled:
            raise SharedMPCError("preprocessing inventory was cancelled")
        mask = self._exact_masks.get(operation_id)
        if mask is None or mask.value.shape != tuple(shape) or mask.bits != bits:
            raise SharedMPCError("matching exact truncation mask is unavailable")
        for bit in range(1, bits):
            triple = self._triples.get(f"{operation_id}.carry.{bit}")
            if triple is None or triple.shape != tuple(shape):
                raise SharedMPCError("exact truncation comparison material is incomplete")

    def cancel(self) -> None:
        if self.fusion is not None:
            self.fusion.cancel()
        if self.indexed is not None:
            self.indexed.cancel()
        self._triples.clear()
        self._masks.clear()
        self._exact_masks.clear()
        for mask in self._fss_masks.values():
            for key in mask.comparison_keys:
                key.cancel()
        self._fss_masks.clear()
        self._fss_key_bytes = 0
        self._cancelled = True

    @property
    def remaining(self) -> int:
        indexed = self.indexed.remaining if self.indexed is not None else 0
        fused = self.fusion.remaining if self.fusion is not None else 0
        return len(self._triples) + len(self._masks) + len(self._exact_masks) + len(self._fss_masks) + indexed + fused

    def require_active(self) -> None:
        if self._cancelled:
            raise SharedMPCError("preprocessing inventory was cancelled")

    def _require_space(self, operation_id: str) -> None:
        if self._cancelled:
            raise SharedMPCError("preprocessing inventory was cancelled")
        if (
            not operation_id
            or operation_id in self._triples
            or operation_id in self._masks
            or operation_id in self._exact_masks
            or operation_id in self._fss_masks
        ):
            raise SharedMPCError("preprocessing operation identifier is invalid or duplicated")
        if self.remaining >= self.capacity:
            raise SharedMPCError("preprocessing inventory capacity exhausted")

    def _require_identity(self, session_id: str, party: int) -> None:
        if session_id != self.session_id or party != self.party:
            raise SharedMPCError("preprocessing request belongs to another party or session")


class SharedComputeParty:
    def __init__(
        self,
        runtime: PartyRuntime,
        peer: SharedPeerConnection,
        preprocessing: PreprocessingSource,
        *,
        max_opening_elements: int,
        truncation: str = "probabilistic",
    ) -> None:
        if max_opening_elements <= 0:
            raise ValueError("opening element limit must be positive")
        if truncation not in (
            "probabilistic", "exact", "fss", "fss_lowbits_exact_highbits", "fss_lowbits_tree_highbits",
        ):
            raise SharedMPCError("shared truncation method is unsupported")
        if (
            runtime.session_id != peer.state.commitment.session_id
            or runtime.party != peer.state.party
            or preprocessing.session_id != runtime.session_id
            or preprocessing.party != runtime.party
        ):
            raise SharedMPCError("shared compute party bindings do not match")
        admission = preprocessing.exact_admission
        if truncation != "probabilistic" and admission is None:
            raise SharedMPCError("exact truncation lacks a peer-bound session admission")
        if admission is not None and (
            admission.session_id != runtime.session_id
            or admission.graph_digest != peer.state.commitment.graph_fingerprint
            or peer.state.commitment.schedule_digest is None
            or admission.schedule_digest != peer.state.commitment.schedule_digest
        ):
            raise SharedMPCError("exact truncation lacks a peer-bound session admission")
        tree = truncation == "fss_lowbits_tree_highbits"
        if admission is not None and any(
            (tree and slot.method not in ("fss", "hybrid_tree"))
            or (not tree and slot.method == "hybrid_tree")
            for slot in admission.slots
        ):
            raise SharedMPCError("party truncation method differs from tree session admission")
        self.runtime = runtime
        self.peer = peer
        self.preprocessing = preprocessing
        self.max_opening_elements = max_opening_elements
        self.truncation_method = truncation
        fusion = getattr(preprocessing, "fusion", None)
        self.score_fusion = None if fusion is None else ScoreFusionParty(
            runtime, peer, fusion, max_opening_elements=max_opening_elements,
        )

    def check_indexed_lookup(self, slot: IndexedLookup) -> IndexedPartyInventory:
        runtime, peer = self.runtime, self.peer
        source = self.preprocessing.indexed
        if (
            self.truncation_method == "probabilistic" or source is None
            or (source.session_id, source.party) != (runtime.session_id, runtime.party)
            or source.graph_digest != peer.state.commitment.graph_fingerprint
            or source.schedule_digest != peer.state.commitment.schedule_digest
        ):
            raise SharedMPCError("indexed lookup lacks a peer-bound party inventory")
        bound_slot = source.bound_slot(slot)
        if (
            bound_slot.elements > self.max_opening_elements
            or ring_opening_payload_bytes(
                runtime.session_id, bound_slot.operation_id, runtime.party, bound_slot.shape, multiply=False,
            ) > peer.max_payload_bytes
            or (bound_slot.conversion_bits + 7) // 8 > peer.max_payload_bytes
        ):
            raise SharedMPCError("indexed lookup exceeds peer opening limit")
        source.check(slot)
        return source

    def check_matrix_product(self, operation_id: str, spec: MatrixProduct) -> LocalPreprocessingInventory:
        runtime, peer, stock = self.runtime, self.peer, self.preprocessing
        if not isinstance(stock, LocalPreprocessingInventory) or self.truncation_method == "probabilistic":
            raise SharedMPCError("matrix multiplication requires peer-bound exact material")
        admission, commitment = stock.exact_admission, peer.state.commitment
        if admission is None or (admission.session_id, admission.graph_digest, admission.schedule_digest) != (
            runtime.session_id, commitment.graph_fingerprint, commitment.schedule_digest,
        ):
            raise SharedMPCError("matrix multiplication requires peer-bound exact material")
        if (
            max(spec.work_elements, prod(spec.opening_shape)) > self.max_opening_elements
            or ring_opening_payload_bytes(
                runtime.session_id, operation_id, runtime.party, spec.opening_shape, multiply=False,
            ) > peer.max_payload_bytes
        ):
            raise SharedMPCError("matrix multiplication exceeds peer opening limits")
        stock.preflight_matrix_multiplication(runtime.session_id, operation_id, spec, runtime.party)
        return stock

    async def lookup_indexed(self, value: SharedTensor, slot: IndexedLookup) -> SharedTensor:
        """Exchange only an index masked in each public row's power-of-two domain."""
        runtime, peer = self.runtime, self.peer
        try:
            runtime._check(value)
            if (value.shape, value.scale) != (slot.shape, slot.input_scale):
                raise SharedMPCError("indexed lookup input differs from admitted geometry or scale")
            source = self.check_indexed_lookup(slot)
            slot = source.bound_slot(slot)
            await peer.handshake()
            share = source.take(slot)
            runtime.burn_indexed_lookup(slot.operation_id)
            masks = np.array([row.domain - 1 for row in slot.rows], dtype=np.uint64)[:, None]
            local = (value.values + share.shift) & masks
            if runtime.party == 0:
                origins = np.array([row.origin for row in slot.rows], dtype=np.int64)[:, None].view(np.uint64)
                local = (local - origins) & masks
            frame = ValueOpeningFrame(runtime.session_id, slot.operation_id, runtime.party, local)
            payload = frame.pack()
            runtime.stats.uploaded_bytes += len(payload)
            remote = await peer.exchange("lookup.indexed.open", slot.operation_id, payload)
            source.require_active()
            if peer.state.status is not SessionStatus.ACTIVE:
                raise SharedMPCError("indexed lookup peer session is inactive")
            opening = ValueOpeningFrame.unpack(remote, max_elements=self.max_opening_elements)
            if (
                (opening.session_id, opening.operation_id, opening.party, opening.value.shape)
                != (runtime.session_id, slot.operation_id, 1 - runtime.party, slot.shape)
                or np.any(opening.value > masks)
            ):
                raise SharedMPCError("indexed lookup opening differs from admitted geometry or domain")
            index = (local + opening.value) & masks

            async def exchange_bits(payload: bytes) -> bytes:
                runtime.stats.uploaded_bytes += len(payload)
                remote_bits = await peer.exchange("lookup.indexed.bit", slot.frame_operations[-1], payload)
                source.require_active()
                if peer.state.status is not SessionStatus.ACTIVE:
                    raise SharedMPCError("indexed lookup peer session is inactive")
                runtime.stats.downloaded_bytes += len(remote_bits)
                return remote_bits

            result = await share.evaluate_online(slot, runtime.party, index, exchange_bits)
            if result.shape != slot.output_shape:
                raise SharedMPCError("indexed lookup output differs from the admitted geometry")
            source.require_active()
            if peer.state.status is not SessionStatus.ACTIVE:
                raise SharedMPCError("indexed lookup peer session is inactive")
            runtime.stats.opened_elements += slot.elements
            runtime.stats.downloaded_bytes += len(remote)
            return SharedTensor(runtime.session_id, f"{slot.operation_id}.result", runtime.party,
                                result, slot.output_scale)
        except BaseException as exc:
            self.preprocessing.cancel()
            peer.state.abort(f"shared indexed lookup failed: {type(exc).__name__}")
            raise

    async def multiply(
        self,
        left: SharedTensor,
        right: SharedTensor,
        operation_id: str,
    ) -> SharedTensor:
        if isinstance(self.peer, ScheduledOpeningPeer):
            try:
                self.peer.check_single(operation_id)
            except BaseException:
                self.preprocessing.cancel()
                raise
        triple = self.preprocessing.take_multiplication(
            self.runtime.session_id,
            operation_id,
            left.shape,
            self.runtime.party,
        )
        try:
            state, opening = self.runtime.begin_multiply(left, right, triple, operation_id)
            peer_payload = await self.peer.exchange("multiply.open", operation_id, opening.pack())
            peer_opening = OpeningFrame.unpack(
                peer_payload,
                max_elements=self.max_opening_elements,
            )
            return self.runtime.finish_multiply(
                state,
                opening,
                peer_opening,
                f"{operation_id}.result",
            )
        except BaseException as exc:
            self.peer.state.abort(f"shared multiplication failed: {type(exc).__name__}")
            raise

    async def multiply_independent(
        self,
        operands: tuple[tuple[SharedTensor, SharedTensor, str], ...],
    ) -> tuple[SharedTensor, ...]:
        """Open already-ready products together, using one fresh triple per ID."""
        peer, runtime = self.peer, self.runtime
        stock = self.preprocessing
        try:
            if (not isinstance(peer, ScheduledOpeningPeer)
                    or not isinstance(stock, LocalPreprocessingInventory)
                    or self.truncation_method == "probabilistic"):
                raise SharedMPCError("independent multiplication requires an exact local-inventory batch session")
            peer.check_batch(tuple(name for _, _, name in operands))
            stock.require_active()
            if sum(left.values.size for left, _, _ in operands) > self.max_opening_elements:
                raise SharedMPCError("independent multiplication exceeds peer opening bounds")
            for left, right, name in operands:
                runtime._check(left)
                runtime._check(right)
                if (
                    left.shape != right.shape
                    or ring_opening_payload_bytes(runtime.session_id, name, runtime.party, left.shape,
                                                  multiply=True) > peer.max_payload_bytes
                ):
                    raise SharedMPCError("independent multiplication exceeds peer opening bounds")
            await peer.handshake()
            pending = []
            for left, right, name in operands:
                triple = stock.take_multiplication(runtime.session_id, name, left.shape, runtime.party)
                if triple.triple_id != name:
                    raise SharedMPCError("independent multiplication triple differs from its operation ID")
                pending.append(runtime.begin_multiply(left, right, triple, name))
            received = await peer.exchange_batch(tuple(
                (opening.operation_id, opening.pack()) for _, opening in pending
            ))
            stock.require_active()
            if peer.state.status is not SessionStatus.ACTIVE:
                raise SharedMPCError("independent multiplication peer session is inactive")
            # Decode all replies before any products can leave this batch.
            remote = tuple(OpeningFrame.unpack(r, max_elements=self.max_opening_elements) for r in received)
            return tuple(
                runtime.finish_multiply(state, local, reply, f"{local.operation_id}.result")
                for (state, local), reply in zip(pending, remote, strict=True)
            )
        except BaseException as exc:
            self.preprocessing.cancel()
            peer.state.abort(f"independent multiplication failed: {type(exc).__name__}")
            raise

    async def truncate(
        self,
        value: SharedTensor,
        operation_id: str,
        *,
        bits: int,
        signed_bound: int,
    ) -> SharedTensor:
        if self.truncation_method == "exact":
            return await self.truncate_exact(
                value, operation_id, bits=bits, signed_bound=signed_bound
            )
        if self.truncation_method in ("fss", "fss_lowbits_exact_highbits", "fss_lowbits_tree_highbits"):
            return await self.truncate_fss(
                value, operation_id, bits=bits, signed_bound=signed_bound
            )
        mask = self.preprocessing.take_truncation(
            self.runtime.session_id,
            operation_id,
            value.shape,
            self.runtime.party,
            bits,
        )
        try:
            state, opening = self.runtime.begin_truncate(
                value,
                mask,
                operation_id,
                signed_bound=signed_bound,
            )
            peer_payload = await self.peer.exchange("truncate.open", operation_id, opening.pack())
            peer_opening = ValueOpeningFrame.unpack(
                peer_payload,
                max_elements=self.max_opening_elements,
            )
            return self.runtime.finish_truncate(
                state,
                opening,
                peer_opening,
                f"{operation_id}.result",
            )
        except BaseException as exc:
            self.peer.state.abort(f"shared truncation failed: {type(exc).__name__}")
            raise

    async def truncate_exact(
        self,
        value: SharedTensor,
        operation_id: str,
        *,
        bits: int,
        signed_bound: int,
    ) -> SharedTensor:
        """Separate-party exact shift using one masked opening and b−1 ANDs.

        This research path accepts only dealer-issued masks and triples. It is
        not an executable decoder placement until a distributed issuer and
        whole-session material budget are compiled and admitted.
        """
        # A rejected commitment aborts the session, not its unopened inventory.
        await self.peer.handshake()
        try:
            if self.truncation_method not in ("exact", "fss_lowbits_exact_highbits"):
                raise SharedMPCError("exact Beaver truncation is not selected for this party")
            self.preprocessing.preflight_exact_truncation(
                self.runtime.session_id, operation_id, value.shape, self.runtime.party, bits
            )
            mask = self.preprocessing.take_exact_truncation(
                self.runtime.session_id, operation_id, value.shape, self.runtime.party, bits
            )
            state, opening = self.runtime.begin_exact_truncate(
                value, mask, operation_id, signed_bound=signed_bound
            )
            peer_payload = await self.peer.exchange(
                "truncate.exact.open", operation_id, opening.pack()
            )
            peer_opening = ValueOpeningFrame.unpack(
                peer_payload, max_elements=self.max_opening_elements
            )
            opened, carry = self.runtime.exact_carry_start(state, opening, peer_opening)
            for bit in range(1, bits):
                mask_bit = SharedTensor(
                    self.runtime.session_id, f"{operation_id}.mask_bit.{bit}", self.runtime.party,
                    np.ascontiguousarray(mask.low_bit_shares[..., bit]), 1,
                )
                product = await self.multiply(
                    carry, mask_bit, f"{operation_id}.carry.{bit}"
                )
                carry = self.runtime.exact_carry_bit(state, opened, carry, product, bit)
            return self.runtime.finish_exact_truncate(
                state, opened, carry, f"{operation_id}.result"
            )
        except BaseException as exc:
            self.preprocessing.cancel()
            self.peer.state.abort(f"shared exact truncation failed: {type(exc).__name__}")
            raise

    async def truncate_fss(
        self,
        value: SharedTensor,
        operation_id: str,
        *,
        bits: int,
        signed_bound: int,
    ) -> SharedTensor:
        """One-use FSS comparison and bit-to-ring conversion over a peer channel."""
        # Keep handshake failure outside the consumption/cancellation guard.
        await self.peer.handshake()
        mask: FssTruncationMaskShare | None = None
        try:
            tree = self.truncation_method == "fss_lowbits_tree_highbits"
            if (
                (not tree and self.truncation_method not in ("fss", "fss_lowbits_exact_highbits"))
                or (self.truncation_method == "fss" and bits > 10)
            ):
                raise SharedMPCError("FSS truncation is not selected for this shift width")
            self.preprocessing.preflight_fss_truncation(
                self.runtime.session_id, operation_id, value.shape, self.runtime.party, bits
            )
            levels = self._preflight_tree_openings(operation_id, value.shape, bits) if tree else ()
            mask = self.preprocessing.take_fss_truncation(
                self.runtime.session_id, operation_id, value.shape, self.runtime.party, bits
            )
            state, opening = self.runtime.begin_exact_truncate(
                value, mask, operation_id, signed_bound=signed_bound
            )
            peer_opening = ValueOpeningFrame.unpack(
                await self.peer.exchange("truncate.fss.open", operation_id, opening.pack()),
                max_elements=self.max_opening_elements,
            )
            opened = self.runtime._open_exact(state, opening, peer_opening)
            comparison = tuple(
                key.less_than_share(int(word & np.uint64((1 << mask.comparison_bits) - 1))) ^ int(secret)
                for key, word, secret in zip(
                    mask.comparison_keys, opened.flat, mask.xor_mask_share.flat, strict=True,
                )
            )
            packed = pack_bit_shares(comparison)
            peer_bits = unpack_bit_shares(
                await self.peer.exchange("truncate.fss.bit", f"{operation_id}.bit", packed),
                int(opened.size),
            )
            self.runtime.stats.uploaded_bytes += len(packed)
            self.runtime.stats.downloaded_bytes += len(packed)
            public_bit = np.asarray(
                tuple(first ^ second for first, second in zip(comparison, peer_bits, strict=True)),
                dtype=np.uint64,
            ).reshape(opened.shape)
            carry = self.runtime.fss_carry_share(state, opened, public_bit)
            if levels:
                carry = await self._reduce_high_borrow(carry, opened, mask, levels)
            else:
                for bit in range(mask.comparison_bits, bits):
                    mask_bit = SharedTensor(
                        self.runtime.session_id, f"{operation_id}.mask_bit.{bit}", self.runtime.party,
                        np.ascontiguousarray(mask.high_bit_shares[..., bit - mask.comparison_bits]), 1,
                    )
                    product = await self.multiply(carry, mask_bit, f"{operation_id}.carry.{bit}")
                    carry = self.runtime.exact_carry_bit(state, opened, carry, product, bit)
            return self.runtime.finish_exact_truncate(
                state, opened, carry, f"{operation_id}.result"
            )
        except BaseException as exc:
            if mask is not None:
                for key in mask.comparison_keys:
                    key.cancel()
            self.preprocessing.cancel()
            self.peer.state.abort(f"shared FSS truncation failed: {type(exc).__name__}")
            raise

    def _preflight_tree_openings(
        self, operation_id: str, shape: tuple[int, ...], bits: int,
    ) -> tuple[tuple[str, tuple[int, ...]], ...]:
        admission = self.preprocessing.exact_admission
        assert admission is not None
        slot = next((s for s in admission.slots if s.operation_id == operation_id), None)
        if slot is None or slot.shape != shape or slot.bits != bits:
            raise SharedMPCError("FSS truncation differs from tree session admission")
        low = slot.low_bits or bits
        levels = tuple(carry_tree_schedule(operation_id, shape, bits - low))
        for name, dims in ((operation_id, shape), *levels):
            if (
                prod(dims) > self.max_opening_elements
                or ring_opening_payload_bytes(
                    self.runtime.session_id, name, self.runtime.party, dims, multiply=name != operation_id,
                ) > self.peer.max_payload_bytes
            ):
                raise SharedMPCError("FSS tree opening exceeds peer element or payload limit")
        return levels

    async def _reduce_high_borrow(
        self, carry: SharedTensor, opened: np.ndarray, mask: FssTruncationMaskShare,
        levels: tuple[tuple[str, tuple[int, ...]], ...],
    ) -> SharedTensor:
        # Each high bit maps b to G + P*b. The initial low borrow is
        # a constant map, so the leftmost segment never needs a P share.
        bits = np.arange(mask.comparison_bits, mask.bits, dtype=np.uint64)
        z = (opened[..., None] >> bits) & np.uint64(1)
        r = mask.high_bit_shares
        generate = (np.uint64(1) - z) * r
        propagate = np.where(z, r, -r)
        if self.runtime.party == 0:
            propagate += np.uint64(1) - z
        g = [carry.values, *np.moveaxis(generate, -1, 0)]
        p = [None, *np.moveaxis(propagate, -1, 0)]
        for level, (name, _) in enumerate(levels):
            low = g[:-1:2]
            high = g[1::2]
            high_propagate = p[1::2]
            low_propagate = p[2:-1:2]
            pairs = len(high)
            # Compose higher after lower: G' = G_hi + P_hi*G_lo,
            # P' = P_hi*P_lo. At leaves G_lo = (1-z_lo)*(1-P_lo),
            # so all but the leftmost G product use P_hi - P' locally.
            if level == 0:
                left, right = high_propagate, [low[0], *low_propagate]
            else:
                left, right = high_propagate + high_propagate[1:], low + low_propagate
            left_batch = np.ascontiguousarray(np.stack(left))
            right_batch = np.ascontiguousarray(np.stack(right))
            products = (await self.multiply(
                SharedTensor(carry.session_id, f"{name}.left", carry.party, left_batch, 1),
                SharedTensor(carry.session_id, f"{name}.right", carry.party, right_batch, 1),
                name,
            )).values
            if level == 0:
                propagated = products[1:]
                public_zero = np.uint64(1) - np.moveaxis(z[..., 1:2 * pairs - 1:2], -1, 0)
                generated = [products[0], *((left_batch[1:] - propagated) * public_zero)]
            else:
                generated, propagated = products[:pairs], products[pairs:]
            tail = len(g) % 2
            g = [h + product for h, product in zip(high, generated, strict=True)] + g[len(g) - tail:]
            p = [None, *propagated, *p[len(p) - tail:]]
        return SharedTensor(
            carry.session_id, f"{mask.mask_id}.carry.tree.result", carry.party,
            np.ascontiguousarray(g[0]), 1,
        )

    async def quantized_linear(
        self,
        value: SharedTensor,
        matrix: PublicQuantizedMatrix,
        operation_id: str,
        *,
        signed_bound: int,
    ) -> tuple[SharedTensor, int]:
        scaled_bound = matrix.scaled_bound(signed_bound)
        result = self.runtime.linear_public(
            value,
            matrix.coefficients,
            f"{operation_id}.coefficients",
            signed_bound=signed_bound,
        )
        result = self.runtime.mul_public_tensor(
            result,
            matrix.row_multipliers,
            f"{operation_id}.row_scale",
        )
        if matrix.scale == 1:
            return result, scaled_bound
        result = self.runtime.reinterpret_scale(
            result,
            value.scale * matrix.scale,
            f"{operation_id}.scaled",
        )
        result = await self.truncate(
            result,
            f"{operation_id}.truncate",
            bits=matrix.scale.bit_length() - 1,
            signed_bound=scaled_bound,
        )
        return result, matrix.output_bound(signed_bound)


class NetworkSharedMLP:
    """Static-scale MLP executed by one party over a live peer connection."""

    def __init__(
        self, party: SharedComputeParty, weights: SharedMLPWeights, *, prefix: str
    ) -> None:
        if not prefix:
            raise SharedMPCError("network shared MLP prefix cannot be empty")
        self.party = party
        self.weights = weights
        self.prefix = prefix

    def bounds(self, hidden_bound: int, scale: int) -> SharedMLPBounds:
        return SharedMLPBounds.for_weights(self.weights, hidden_bound, scale)

    async def run(
        self, hidden: SharedTensor, *, hidden_bound: int, batch_gate_up: bool = False,
        gate_fusion: NetworkGateFusion | None = None,
    ) -> SharedTensor:
        if gate_fusion == CARRY_GATE_FUSION:
            from .shared_mlp_fusion import run_mlp_with_carry_floors

            return await run_mlp_with_carry_floors(
                self.party, self.weights, hidden, prefix=self.prefix,
                hidden_bound=hidden_bound, batch_gate_up=batch_gate_up,
            )
        try:
            scale = hidden.scale
            if scale < 2 or scale & (scale - 1):
                raise SharedMPCError("network shared MLP scale must be a power of two of at least two")
            bounds = self.bounds(hidden_bound, scale)
            if bounds.gate > scale:
                raise SharedMPCError("quadratic SiLU is calibrated only for gate values in [-1, 1]")
            lookup, reuse, linearized = _network_gate_plan(
                self.weights, hidden.shape, hidden_bound=hidden_bound, scale=scale, prefix=self.prefix,
                method=gate_fusion,
            )
            if lookup is not None:
                self.party.check_indexed_lookup(lookup)
            return await self._run(
                hidden, bounds, batch_gate_up=batch_gate_up, lookup=lookup, reuse=reuse, linearized=linearized,
            )
        except BaseException as exc:
            if gate_fusion is not None:
                self.party.preprocessing.cancel()
                self.party.peer.state.abort(f"shared MLP gate fusion failed: {type(exc).__name__}")
            raise

    async def _run(
        self, hidden: SharedTensor, bounds: SharedMLPBounds, *, batch_gate_up: bool,
        lookup: IndexedLookup | None, reuse: GateProjectionReuse | None = None,
        linearized: PublicQuantizedMatrix | None = None,
    ) -> SharedTensor:
        scale, hidden_bound = hidden.scale, bounds.hidden
        if linearized is not None and (not batch_gate_up or self.weights.up_matrix.scale == 1):
            activation, _ = await self.party.quantized_linear(
                hidden, linearized, f"{self.prefix}.gate_linearized", signed_bound=hidden_bound,
            )
            up, _ = await self.party.quantized_linear(
                hidden, self.weights.up_matrix, f"{self.prefix}.up_quantize", signed_bound=hidden_bound,
            )
        elif reuse is not None:
            result, projected = await self._lookup_projection(hidden, bounds, reuse)
            if reuse.fused_product:
                product = SharedTensor(result.session_id, result.tensor_id, result.party,
                                       result.values.reshape(projected.shape), result.scale)
                return await self._down(product, bounds)
            if reuse.raw_matrix is None:
                up = projected
                activation = SharedTensor(result.session_id, result.tensor_id, result.party,
                                          result.values.reshape(up.shape), result.scale)
            else:
                columns = result.values.reshape((*projected.shape, 2))
                activation = SharedTensor(result.session_id, f"{self.prefix}.activation", result.party,
                                          np.ascontiguousarray(columns[..., 0]), result.scale)
                # Columns are produced in gate order; restore up order before
                # multiplying so each gate uses the up value from its own lane.
                up = SharedTensor(result.session_id, f"{self.prefix}.up", result.party,
                                  np.ascontiguousarray(columns[..., 1][..., np.argsort(reuse.up_lanes)]), result.scale)
        elif batch_gate_up:
            if linearized is None:
                matrix = PublicQuantizedMatrix.stack((self.weights.gate_matrix, self.weights.up_matrix))
                name, expected = "gate_up_quantize", max(bounds.gate, bounds.up)
            else:
                matrix = batched_linearized_projection(linearized, self.weights.up_matrix, hidden_bound)
                name, expected = "gate_up_linearized", max(linearized.output_bound(hidden_bound), bounds.up)
            combined, bound = await self.party.quantized_linear(
                hidden, matrix, f"{self.prefix}.{name}", signed_bound=hidden_bound,
            )
            if bound != expected:
                raise SharedMPCError("batched shared MLP quantization bound mismatch")
            gate, up = (
                SharedTensor(combined.session_id, f"{self.prefix}.{name}", combined.party,
                             np.ascontiguousarray(values), combined.scale)
                for name, values in zip(("gate", "up"), np.split(combined.values, 2, axis=-1), strict=True)
            )
            if linearized is not None:
                activation = gate
        else:
            gate, gate_bound = await self.party.quantized_linear(
                hidden, self.weights.gate_matrix, f"{self.prefix}.gate_quantize",
                signed_bound=hidden_bound,
            )
            up, up_bound = await self.party.quantized_linear(
                hidden, self.weights.up_matrix, f"{self.prefix}.up_quantize",
                signed_bound=hidden_bound,
            )
            if gate_bound != bounds.gate or up_bound != bounds.up:
                raise SharedMPCError("network shared MLP quantization bound mismatch")
        if reuse is None and linearized is None:
            if lookup is None:
                activation = await self._activate(gate, bounds)
            else:
                indexed = SharedTensor(gate.session_id, gate.tensor_id, gate.party, gate.values.reshape(lookup.shape), scale)
                result = await self.party.lookup_indexed(indexed, lookup)
                activation = SharedTensor(result.session_id, result.tensor_id, result.party,
                                          result.values.reshape(gate.shape), result.scale)
        if isinstance(lookup, FoldedProductLookup):
            return await self._down(await lookup.run(self.party, activation, up), bounds)
        product = await self.party.multiply(activation, up, f"{self.prefix}.gate_product")
        product = await self.party.truncate(
            product,
            f"{self.prefix}.product_truncate",
            bits=scale.bit_length() - 1,
            signed_bound=bounds.product,
        )
        return await self._down(product, bounds)

    async def _down(self, product: SharedTensor, bounds: SharedMLPBounds) -> SharedTensor:
        output, output_bound = await self.party.quantized_linear(
            product,
            self.weights.down_matrix,
            f"{self.prefix}.down_quantize",
            signed_bound=bounds.product // product.scale + 1,
        )
        if output_bound != bounds.output:
            raise SharedMPCError("network shared MLP output bound mismatch")
        return output

    async def _lookup_projection(
        self, hidden: SharedTensor, bounds: SharedMLPBounds, reuse: GateProjectionReuse,
    ) -> tuple[SharedTensor, SharedTensor]:
        if reuse.raw_matrix is None:
            up, up_bound = await self.party.quantized_linear(
                hidden, self.weights.up_matrix, f"{self.prefix}.up_quantize", signed_bound=bounds.hidden,
            )
            if up_bound != bounds.up:
                raise SharedMPCError("shared MLP up projection bound mismatch")
            return await self.party.lookup_indexed(reuse.gate_inputs(up), reuse.slot), up

        raw, _ = await self.party.quantized_linear(
            hidden, reuse.raw_matrix, f"{self.prefix}.raw_quantize", signed_bound=bounds.hidden,
        )
        index = SharedTensor(raw.session_id, raw.tensor_id, raw.party, raw.values.reshape(reuse.slot.shape), raw.scale)
        return await self.party.lookup_indexed(index, reuse.slot), raw

    async def _activate(self, gate: SharedTensor, bounds: SharedMLPBounds) -> SharedTensor:
        runtime, scale = self.party.runtime, gate.scale
        square = await self.party.multiply(gate, gate, f"{self.prefix}.gate_square")
        linear = runtime.mul_public(gate, 2 * scale, f"{self.prefix}.gate_linear")
        linear = runtime.reinterpret_scale(linear, scale * scale, f"{self.prefix}.gate_aligned")
        numerator = runtime.add(linear, square, f"{self.prefix}.activation_numerator")
        numerator = runtime.reinterpret_scale(
            numerator,
            4 * scale * scale,
            f"{self.prefix}.activation_scaled",
        )
        return await self.party.truncate(
            numerator,
            f"{self.prefix}.activation_truncate",
            bits=scale.bit_length() + 1,
            signed_bound=bounds.activation_numerator,
        )
