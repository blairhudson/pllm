"""Exact private greedy selection over a bounded public vocabulary."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from math import prod
from typing import Literal

import numpy as np

from .shared_mpc import SharedMPCError, SharedTensor, ring_opening_payload_bytes
from .shared_output import TokenShare
from .shared_party import SharedComputeParty
from .shared_vocabulary_compare import FastVocabularyInventory, VocabularyComparison


@dataclass(frozen=True, slots=True)
class VocabularySelection:
    token: TokenShare
    embedding: SharedTensor
    projected_embedding: SharedTensor | None = None


@dataclass(frozen=True, slots=True, eq=False)
class PrivateVocabularyPlan:
    """Candidate IDs are embedding row indices, ordered from lowest to highest.

    ``logit_bound`` applies to encoded signed integers and must be guaranteed
    by the caller's model or input contract. Both parties must bind this public
    plan in their graph commitment. No range proof or malicious-party security
    is provided by this component.
    """

    embeddings: np.ndarray
    logit_bound: int
    embedding_scale: int
    algorithm: Literal["tree", "radix_fss"] = "tree"
    projected_embeddings: np.ndarray | None = None

    def __post_init__(self) -> None:
        rows = self.embeddings
        if not isinstance(rows, np.ndarray) or rows.ndim != 2 or rows.dtype != np.int64:
            raise SharedMPCError("private vocabulary requires a signed int64 embedding matrix")
        count, width = rows.shape
        if not 4 <= count <= 256 or count & (count - 1) or width < 1:
            raise SharedMPCError("private vocabulary needs 4–256 power-of-two candidates and a positive width")
        if type(self.logit_bound) is not int or not 0 < 2 * self.logit_bound < 1 << 62:
            raise SharedMPCError("private vocabulary logit differences must fit the exact signed floor gap")
        if type(self.embedding_scale) is not int or self.embedding_scale <= 0:
            raise SharedMPCError("private vocabulary embedding scale must be positive")
        if self.algorithm not in ("tree", "radix_fss"):
            raise SharedMPCError("unsupported private vocabulary algorithm")
        # Keep the committed public data immutable, even if the caller retains
        # a writable reference to the source matrix.
        object.__setattr__(self, "embeddings", np.frombuffer(rows.tobytes(), dtype=np.int64).reshape(rows.shape))
        projected = self.projected_embeddings
        if projected is not None:
            if (self.algorithm != "radix_fss" or not isinstance(projected, np.ndarray)
                    or projected.dtype != np.int64 or projected.ndim != 2
                    or projected.shape[0] != count or projected.shape[1] < 1):
                raise SharedMPCError("projected vocabulary rows require matching signed int64 radix records")
            object.__setattr__(self, "projected_embeddings",
                               np.frombuffer(projected.tobytes(), dtype=np.int64).reshape(projected.shape))

    @property
    def candidates(self) -> int:
        return self.embeddings.shape[0]

    def graph_fields(self) -> dict:
        fields = dict(embeddings=self.embeddings, logit_bound=self.logit_bound, embedding_scale=self.embedding_scale)
        if self.algorithm != "tree":
            fields["algorithm"] = self.algorithm
        if self.projected_embeddings is not None:
            fields["projected_embeddings"] = self.projected_embeddings
        return fields

    @property
    def _record_width(self) -> int:
        projected = self.projected_embeddings
        return 1 + self.embeddings.shape[1] + (0 if projected is None else projected.shape[1])

    @property
    def _compact_records(self) -> bool:
        # One-hot record movement saves bandwidth for wide rows. Narrow
        # rows stay packed because their score/ID/embedding move is smaller.
        return self.algorithm == "radix_fss" and self._record_width >= 2 * (
            self.candidates.bit_length() - 1
        )

    def comparison_slots(self, operation: str) -> tuple[VocabularyComparison, ...]:
        """Return supplemental offline comparison slots for the opt-in algorithm."""
        geometry = self._comparison_geometry(operation)
        if self.algorithm == "tree":
            return ()
        digest = hashlib.sha256(repr((self.embeddings.shape, self.logit_bound, self.embedding_scale)).encode())
        digest.update(self.embeddings.astype("<i8", copy=False).tobytes())
        projected = self.projected_embeddings
        if projected is not None:
            digest.update(repr(("projected", projected.shape)).encode())
            digest.update(projected.astype("<i8", copy=False).tobytes())
        tag = digest.hexdigest()
        return tuple(VocabularyComparison(name, shape, bits, tag) for name, shape, bits in geometry)

    def _comparison_geometry(self, operation: str) -> list[tuple[str, tuple[int, int], int]]:
        if not isinstance(operation, str) or not operation or len(operation.encode()) > 96:
            raise SharedMPCError("private vocabulary operation prefix is invalid")
        bits = (2 * self.logit_bound).bit_length()
        return [(f"{operation}.{level}.compare", (self.candidates >> (level + 1), 1), bits)
                for level in range(self.candidates.bit_length() - 1)]

    def schedule(self, operation: str) -> tuple[list[tuple[str, tuple[int, ...], int]], dict[str, tuple[int, ...]]]:
        """Stock floors and one Beaver move per level; radix floors have separate slots."""
        geometry = self._comparison_geometry(operation)
        products = {}
        for level, (_, (pairs, _), _) in enumerate(geometry):
            # First round's index and embedding moves are public-affine.
            # Final round does not need to retain the selected logit.
            record_width = 1 << (level + 1) if self._compact_records else self._record_width
            columns = 1 if level == 0 else record_width + int(pairs > 1)
            products[f"{operation}.{level}.move"] = (pairs, columns)
        return geometry if self.algorithm == "tree" else [], products

    def check_move_budget(
        self, operation: str, *, session_id: str, max_opening_elements: int, max_payload_bytes: int,
    ) -> None:
        """Preflight the record-move batches against the existing peer limits."""
        _, products = self.schedule(operation)
        for name, shape in products.items():
            elements = prod(shape)
            payload = ring_opening_payload_bytes(session_id, name, 0, shape, multiply=True)
            if elements > max_opening_elements or payload > max_payload_bytes:
                raise SharedMPCError(
                    f"private vocabulary move {name} exceeds peer limits: "
                    f"{elements} elements (limit {max_opening_elements}), "
                    f"{payload} payload bytes (limit {max_payload_bytes})"
                )

    async def select(
        self, party: SharedComputeParty, logits: SharedTensor, operation: str,
    ) -> VocabularySelection:
        """Select one index share and embedding share from a party's (1, N) logits."""
        runtime, peer = party.runtime, party.peer
        try:
            runtime._check(logits)
            if logits.shape != (1, self.candidates):
                raise SharedMPCError("private vocabulary needs one complete logit share row")
            admission = party.preprocessing.exact_admission
            if party.truncation_method == "probabilistic" or admission is None:
                raise SharedMPCError("private vocabulary requires admitted exact comparison")
            floors, products = self.schedule(operation)
            slots = {slot.operation_id: (slot.shape, slot.bits) for slot in admission.slots}
            if any(slots.get(name) != (shape, bits) for name, shape, bits in floors):
                raise SharedMPCError("private vocabulary comparisons differ from session admission")
            fast = None
            if self.algorithm == "radix_fss":
                fast = party.preprocessing
                if not isinstance(fast, FastVocabularyInventory):
                    raise SharedMPCError("private vocabulary lacks admitted radix FSS comparisons")
                fast_slots = self.comparison_slots(operation)
                fast.check_comparisons(party, fast_slots)
            self.check_move_budget(
                operation, session_id=runtime.session_id, max_opening_elements=party.max_opening_elements,
                max_payload_bytes=peer.max_payload_bytes,
            )
            await peer.handshake()

            def share(name: str, values: np.ndarray, scale: int = 1) -> SharedTensor:
                return SharedTensor(runtime.session_id, name, runtime.party, np.ascontiguousarray(values), scale)

            scores = logits.values.reshape(-1, 1)
            ids = np.arange(self.candidates, dtype=np.uint64)[:, None]
            compact = self._compact_records
            public_fields = [ids, self.embeddings.view(np.uint64)]
            if self.projected_embeddings is not None:
                public_fields.append(self.projected_embeddings.view(np.uint64))
            if compact:
                public_left = np.array([1, 0], dtype=np.uint64)
                public_right = np.array([0, 1], dtype=np.uint64)
            else:
                public = np.concatenate(public_fields, axis=1)
                public_left, public_right = public[::2], public[1::2]
            for level, ((compare, _, bits), (move, (_, columns))) in enumerate(
                zip(self._comparison_geometry(operation), products.items(), strict=True)
            ):
                left, right = scores[::2], scores[1::2]
                # Each left subtree precedes its right sibling. Strict comparison
                # therefore preserves the lowest index on ties at every level.
                diff = share(compare, left - right, 1 << bits)
                if fast is None:
                    sign = await party.truncate(diff, compare, bits=bits, signed_bound=2 * self.logit_bound)
                else:
                    sign = await fast.floor(party, diff, fast_slots[level], signed_bound=2 * self.logit_bound)
                choose_right = runtime.mul_public(sign, -1, f"{move}.choice")
                if level == 0:
                    record_shape = (left.shape[0], public_left.shape[-1])
                    choice = runtime.broadcast_last(choose_right, record_shape[1], f"{move}.public_choice")
                    delta = runtime.mul_public_tensor(
                        choice, np.broadcast_to(public_right - public_left, record_shape), f"{move}.public_delta",
                    )
                    records = runtime.add_public(delta, np.broadcast_to(public_left, record_shape),
                                                 f"{move}.record").values
                    selected = await party.multiply(choose_right, share(f"{move}.delta", right - left), move)
                    scores = left + selected.values
                    continue

                final = left.shape[0] == 1
                if compact:
                    # Left/right child one-hots occupy disjoint halves of
                    # the parent's public subtree. Carry only these shares.
                    zeros = np.zeros_like(records[::2])
                    base = np.concatenate((records[::2], zeros), axis=1)
                    delta = np.concatenate((-records[::2], records[1::2]), axis=1)
                    if not final:
                        base = np.concatenate((left, base), axis=1)
                        delta = np.concatenate((right - left, delta), axis=1)
                else:
                    packed = records if final else np.concatenate((scores, records), axis=1)
                    base = packed[::2]
                    delta = packed[1::2] - base
                selected = await party.multiply(
                    runtime.broadcast_last(choose_right, columns, f"{move}.packed_choice"),
                    share(f"{move}.delta", delta), move,
                )
                updated = base + selected.values
                if final:
                    records = updated
                else:
                    scores, records = updated[:, :1], updated[:, 1:]

            if compact:
                records = np.concatenate([records @ field for field in public_fields], axis=1)
            token_value = int(records[0, 0])
            embedding_end = 1 + self.embeddings.shape[1]
            token = TokenShare(
                runtime.session_id, operation, bytes.fromhex(peer.state.commitment.digest),
                peer.state.channel_id, runtime.party, token_value,
            )
            embedding = share(f"{operation}.embedding", records[None, :, 1:embedding_end], self.embedding_scale)
            projected = None
            if self.projected_embeddings is not None:
                projected = share(f"{operation}.qkv", records[None, :, embedding_end:], self.embedding_scale)
            return VocabularySelection(token, embedding, projected)
        except BaseException as exc:
            peer.state.abort(f"private vocabulary selection failed: {type(exc).__name__}")
            party.preprocessing.cancel()
            raise
