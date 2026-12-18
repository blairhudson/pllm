"""Exact private greedy selection over a bounded public vocabulary."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod

import numpy as np

from .shared_mpc import SharedMPCError, SharedTensor, ring_opening_payload_bytes
from .shared_output import TokenShare
from .shared_party import SharedComputeParty


@dataclass(frozen=True, slots=True)
class VocabularySelection:
    token: TokenShare
    embedding: SharedTensor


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
        # Keep the committed public data immutable, even if the caller retains
        # a writable reference to the source matrix.
        object.__setattr__(self, "embeddings", np.frombuffer(rows.tobytes(), dtype=np.int64).reshape(rows.shape))

    @property
    def candidates(self) -> int:
        return self.embeddings.shape[0]

    def schedule(self, operation: str) -> tuple[list[tuple[str, tuple[int, ...], int]], dict[str, tuple[int, ...]]]:
        """One batched comparison floor and one Beaver move per tree level."""
        if not isinstance(operation, str) or not operation or len(operation.encode()) > 96:
            raise SharedMPCError("private vocabulary operation prefix is invalid")
        floors, products = [], {}
        pairs = self.candidates // 2
        width = self.embeddings.shape[1]
        bits = (2 * self.logit_bound).bit_length()
        for level in range(self.candidates.bit_length() - 1):
            floors.append((f"{operation}.{level}.compare", (pairs, 1), bits))
            # First round's index and embedding moves are public-affine.
            # Final round does not need to retain the selected logit.
            columns = 1 if level == 0 else width + (1 if pairs == 1 else 2)
            products[f"{operation}.{level}.move"] = (pairs, columns)
            pairs //= 2
        return floors, products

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
            self.check_move_budget(
                operation, session_id=runtime.session_id, max_opening_elements=party.max_opening_elements,
                max_payload_bytes=peer.max_payload_bytes,
            )
            await peer.handshake()

            def share(name: str, values: np.ndarray, scale: int = 1) -> SharedTensor:
                return SharedTensor(runtime.session_id, name, runtime.party, np.ascontiguousarray(values), scale)

            scores = logits.values.reshape(-1, 1)
            ids = np.arange(self.candidates, dtype=np.uint64)[:, None]
            public = np.concatenate((ids, self.embeddings.view(np.uint64)), axis=1)
            for level, ((compare, _, bits), (move, (_, columns))) in enumerate(
                zip(floors, products.items(), strict=True)
            ):
                left, right = scores[::2], scores[1::2]
                # Each left subtree precedes its right sibling. Strict comparison
                # therefore preserves the lowest index on ties at every level.
                sign = await party.truncate(
                    share(compare, left - right, 1 << bits), compare,
                    bits=bits, signed_bound=2 * self.logit_bound,
                )
                choose_right = runtime.mul_public(sign, -1, f"{move}.choice")
                if level == 0:
                    choice = runtime.broadcast_last(choose_right, public.shape[1], f"{move}.public_choice")
                    delta = runtime.mul_public_tensor(choice, public[1::2] - public[::2], f"{move}.public_delta")
                    records = runtime.add_public(delta, public[::2], f"{move}.record").values
                    selected = await party.multiply(choose_right, share(f"{move}.delta", right - left), move)
                    scores = left + selected.values
                    continue

                final = left.shape[0] == 1
                packed = records if final else np.concatenate((scores, records), axis=1)
                base = packed[::2]
                selected = await party.multiply(
                    runtime.broadcast_last(choose_right, columns, f"{move}.packed_choice"),
                    share(f"{move}.delta", packed[1::2] - base), move,
                )
                updated = base + selected.values
                if final:
                    records = updated
                else:
                    scores, records = updated[:, :1], updated[:, 1:]

            token = TokenShare(
                runtime.session_id, operation, bytes.fromhex(peer.state.commitment.digest),
                peer.state.channel_id, runtime.party, int(records[0, 0]),
            )
            embedding = share(f"{operation}.embedding", records[None, :, 1:], self.embedding_scale)
            return VocabularySelection(token, embedding)
        except BaseException as exc:
            peer.state.abort(f"private vocabulary selection failed: {type(exc).__name__}")
            party.preprocessing.cancel()
            raise
