"""Exact private greedy selection over a bounded public vocabulary."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from math import prod
from typing import Literal

import numpy as np

from .shared_boolean_comparison import BooleanCarryComparison
from .shared_compact_fss import ArithmeticComparisons
from .shared_floor_pack import WIDE_ARITHMETIC_BITS
from .shared_indexed import IndexedLookup
from .shared_mpc import SharedMPCError, SharedTensor, ring_opening_payload_bytes
from .shared_output import TokenShare
from .shared_party import SharedComputeParty
from .shared_vocabulary_compare import FastVocabularyInventory, VocabularyComparison
from .shared_vocabulary_domains import SINGLE_OPENING_VOCABULARY_LIMIT
from .shared_vocabulary_moves import CompressedVocabularyMoves, VocabularyMoveLayout
from .shared_vocabulary_winner_moves import WINNER_MOVE_LEVELS, VocabularyWinnerMove
from .shared_wide import (
    DENSE_SPLIT_TWO_EXCHANGE_METHOD, PACKED_SPLIT_COMPACT_BITS, PACKED_SPLIT_METHOD,
    WideComputeParty, WidePreprocessingInventory, dense_split_widths,
    _ARITHMETIC_DCF_METHODS,
    _TWO_EXCHANGE_SPLIT_METHODS,
    _split_payload_bytes,
)


@dataclass(frozen=True, slots=True)
class VocabularySelection:
    token: TokenShare
    embedding: SharedTensor
    projected_embedding: SharedTensor | None = None


@dataclass(frozen=True, slots=True, eq=False)
class PrivateVocabularyPlan:
    """Embedding rows are ordered by candidate ID, lowest first.

    ``logit_bound`` applies to encoded signed integers and must be guaranteed
    by the caller's model or input contract. Both parties must bind this public
    plan in their graph commitment. No range proof or malicious-party security
    is provided by this component.

    ``single_opening`` admits each radix sign comparison as a 16-bit exact
    arithmetic floor (``wide_arithmetic=True`` at preparation). A compacted
    roster can retain its original IDs and token reconstruction bound.
    ``compressed_moves`` opts into affine record moves and may schedule one
    extra Beaver exchange to join lower and upper tournament bands.
    ``split_selector_levels`` overrides the first N single-opening comparison
    batches, including winner-move batches, with exact packed split-byte floors.
    ``packed_split_two_exchange`` cuts that overhead to one exchange per split level.
    ``split_comparison_bound`` enables 14-bit floors on the packed split prefix.
    It must bound the absolute difference between any two input logits; a
    feedback plan verifies this contract from its complete public output head.
    ``boolean_selector_levels`` replaces the first N comparisons of that
    split prefix with Boolean carry circuits and arithmetic bit conversion.
    ``parallel_winner_moves`` replaces the final five binary levels with two
    batched winner moves. It requires the associated indexed lookup slots.
    """

    embeddings: np.ndarray
    logit_bound: int
    embedding_scale: int
    algorithm: Literal["tree", "radix_fss"] = "tree"
    projected_embeddings: np.ndarray | None = None
    single_opening: bool = False
    original_ids: tuple[int, ...] | None = None
    original_count: int | None = None
    compressed_moves: bool = False
    split_selector_levels: int = 0
    packed_split_two_exchange: bool = False
    parallel_winner_moves: bool = False
    split_comparison_bound: int | None = field(default=None, kw_only=True)
    boolean_selector_levels: int = field(default=0, kw_only=True)

    def __post_init__(self) -> None:
        rows = self.embeddings
        if not isinstance(rows, np.ndarray) or rows.ndim != 2 or rows.dtype != np.int64:
            raise SharedMPCError("private vocabulary requires a signed int64 embedding matrix")
        if type(self.single_opening) is not bool or (self.single_opening and self.algorithm != "radix_fss"):
            raise SharedMPCError("private vocabulary single opening requires radix FSS")
        if type(self.compressed_moves) is not bool:
            raise SharedMPCError("private vocabulary compressed moves must be boolean")
        count, width = rows.shape
        maximum = SINGLE_OPENING_VOCABULARY_LIMIT if self.single_opening else 256
        if not 4 <= count <= maximum or count & (count - 1) or width < 1:
            raise SharedMPCError(f"private vocabulary needs 4–{maximum} power-of-two candidates and a positive width")
        if (type(self.split_selector_levels) is not int or not 0 <= self.split_selector_levels < count.bit_length()
                or (self.split_selector_levels and not self.single_opening)):
            raise SharedMPCError("split selector levels must name a prefix of the single-opening tournament")
        if type(self.packed_split_two_exchange) is not bool or (
            self.packed_split_two_exchange and not self.split_selector_levels
        ):
            raise SharedMPCError("two-exchange packed split requires split selector levels")
        if (
            type(self.boolean_selector_levels) is not int
            or not 0 <= self.boolean_selector_levels <= min(self.split_selector_levels, self._binary_levels)
            or (self.boolean_selector_levels and type(self) is not PrivateVocabularyPlan)
        ):
            raise SharedMPCError("Boolean selector levels must name a binary comparison prefix within split levels")
        if type(self.parallel_winner_moves) is not bool or (
            self.parallel_winner_moves and (
                not self.single_opening or self.compressed_moves or self._binary_levels < 1
                or self.split_selector_levels > self._binary_levels + 2
            )
        ):
            raise SharedMPCError("parallel winner moves require a single-opening binary prefix and separate records")
        if type(self.logit_bound) is not int or not 0 < 2 * self.logit_bound < 1 << 62:
            raise SharedMPCError("private vocabulary logit differences must fit the exact signed floor gap")
        if self.single_opening and 2 * self.logit_bound >= 1 << WIDE_ARITHMETIC_BITS:
            raise SharedMPCError("private vocabulary single opening requires logit differences below 2**16")
        if self.split_comparison_bound is not None and (
            type(self.split_comparison_bound) is not int
            or not 0 < self.split_comparison_bound < 1 << PACKED_SPLIT_COMPACT_BITS
            or not 0 < self.split_selector_levels <= self._binary_levels
        ):
            raise SharedMPCError("compact split comparison requires a strict difference bound and a split prefix")
        if type(self.embedding_scale) is not int or self.embedding_scale <= 0:
            raise SharedMPCError("private vocabulary embedding scale must be positive")
        if self.algorithm not in ("tree", "radix_fss"):
            raise SharedMPCError("unsupported private vocabulary algorithm")
        ids, original_count = self.original_ids, self.original_count
        if ids is not None or original_count is not None:
            if (
                not self.single_opening or type(ids) is not tuple or len(ids) != count
                or type(original_count) is not int or not 1 <= original_count <= SINGLE_OPENING_VOCABULARY_LIMIT
                or any(type(token) is not int or not 0 <= token < original_count for token in ids)
                or any(left > right for left, right in zip(ids, ids[1:]))
            ):
                raise SharedMPCError("private vocabulary original IDs require a bounded, ordered single-opening roster")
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
        if self.single_opening:
            fields["single_opening"] = True
        if self.compressed_moves:
            fields["compressed_moves"] = True
        if self.split_selector_levels:
            fields["split_selector_levels"] = self.split_selector_levels
        if self.split_comparison_bound is not None:
            fields["split_comparison_bound"] = self.split_comparison_bound
        if self.boolean_selector_levels:
            fields["boolean_selector_levels"] = self.boolean_selector_levels
        if self.packed_split_two_exchange:
            fields["packed_split_two_exchange"] = True
        if self.parallel_winner_moves:
            fields["parallel_winner_moves"] = True
        if self.original_ids is not None:
            fields["original_ids"] = self.original_ids
            fields["original_count"] = self.original_count
        if self.projected_embeddings is not None:
            fields["projected_embeddings"] = self.projected_embeddings
        return fields

    @property
    def _record_width(self) -> int:
        projected = self.projected_embeddings
        return 1 + self.embeddings.shape[1] + (0 if projected is None else projected.shape[1])

    @property
    def _compact_records(self) -> bool:
        # Use one-hot records to bound moves at larger candidate counts.
        # In smaller vocabularies, pack narrow rows when that moves less data.
        if self.single_opening and self.candidates > 256:
            return True
        return self.algorithm == "radix_fss" and self._record_width >= 2 * (
            self.candidates.bit_length() - 1
        )

    def comparison_slots(self, operation: str) -> tuple[VocabularyComparison, ...]:
        """Return supplemental offline comparison slots for the opt-in algorithm."""
        geometry = self._comparison_geometry(operation)
        if self.algorithm == "tree" or self.single_opening:
            return ()
        digest = hashlib.sha256(repr((self.embeddings.shape, self.logit_bound, self.embedding_scale)).encode())
        digest.update(self.embeddings.astype("<i8", copy=False).tobytes())
        projected = self.projected_embeddings
        if projected is not None:
            digest.update(repr(("projected", projected.shape)).encode())
            digest.update(projected.astype("<i8", copy=False).tobytes())
        tag = digest.hexdigest()
        return tuple(VocabularyComparison(name, shape, bits, tag) for name, shape, bits in geometry)

    @property
    def _binary_levels(self) -> int:
        return self.candidates.bit_length() - 1 - WINNER_MOVE_LEVELS * self.parallel_winner_moves

    def _winner_moves(self, operation: str) -> tuple[VocabularyWinnerMove, ...]:
        if not self.parallel_winner_moves:
            return ()
        compact = self._compact_records
        width = (1 << self._binary_levels) if compact else self._record_width
        return (
            VocabularyWinnerMove(f"{operation}.winner4", 4, 8, width, compact),
            VocabularyWinnerMove(f"{operation}.winner8", 8, 1, 4 * width if compact else width, compact),
        )

    def winner_move_lookup_slots(self, operation: str) -> tuple[IndexedLookup, ...]:
        """Return the typed lookup slots to admit with this step."""
        return tuple(stage.lookup for stage in self._winner_moves(operation))

    def boolean_comparison_slots(self, operation: str) -> tuple[BooleanCarryComparison, ...]:
        """Admit Boolean comparison material separately from arithmetic floors."""
        if not self.boolean_selector_levels:
            return ()
        bound = 2 * self.logit_bound
        if self.split_comparison_bound is not None:
            bound = min(bound, self.split_comparison_bound)
        return tuple(
            BooleanCarryComparison(name, shape, bound)
            for name, shape, _ in self._comparison_geometry(operation)[:self.boolean_selector_levels]
        )

    def _comparison_bits(self, level: int) -> int:
        if not self.single_opening:
            return (2 * self.logit_bound).bit_length()
        if self.split_comparison_bound is not None and level < self.split_selector_levels:
            return PACKED_SPLIT_COMPACT_BITS
        return WIDE_ARITHMETIC_BITS

    def _difference_bound(self, bits: int) -> int:
        if bits == PACKED_SPLIT_COMPACT_BITS and self.split_comparison_bound is not None:
            return self.split_comparison_bound
        return 2 * self.logit_bound

    def _comparison_geometry(self, operation: str) -> list[tuple[str, tuple[int, int], int]]:
        if not isinstance(operation, str) or not operation or len(operation.encode()) > 96:
            raise SharedMPCError("private vocabulary operation prefix is invalid")
        geometry = [(f"{operation}.{level}.compare", (self.candidates >> (level + 1), 1), self._comparison_bits(level))
                    for level in range(self._binary_levels)]
        geometry.extend(stage.comparison for stage in self._winner_moves(operation))
        return geometry

    def schedule(self, operation: str) -> tuple[list[tuple[str, tuple[int, ...], int]], dict[str, tuple[int, ...]]]:
        """Schedule per-level moves and any deferred compressed record join."""
        geometry = self._comparison_geometry(operation)
        floors = geometry[self.boolean_selector_levels:] if self.algorithm == "tree" or self.single_opening else []
        if self.compressed_moves:
            return floors, self._move_layout.shapes(operation)
        products = {}
        for level, (_, (pairs, _), _) in enumerate(geometry[:self._binary_levels]):
            # First round's index and embedding moves are public-affine.
            # Final round does not need to retain the selected logit.
            record_width = 1 << (level + 1) if self._compact_records else self._record_width
            columns = 1 if level == 0 else record_width + int(pairs > 1)
            products[f"{operation}.{level}.move"] = (pairs, columns)
        products.update(stage.move for stage in self._winner_moves(operation))
        return floors, products

    @property
    def _move_layout(self) -> VocabularyMoveLayout:
        return VocabularyMoveLayout.choose(self.candidates, self._record_width, self._compact_records)

    def check_single_opening(self, party: SharedComputeParty, operation: str) -> None:
        """Preflight every sign floor for this selector before opening any values."""
        if not self.single_opening:
            return
        source = party.preprocessing
        if not isinstance(party, WideComputeParty) or not isinstance(source, WidePreprocessingInventory):
            raise SharedMPCError("private vocabulary single opening requires wide arithmetic inventory")
        peer = party.peer
        commitment = peer.state.commitment
        # The stock exact admission omits floors served by the wide adapter.
        admission = source.wide_admission
        if (admission.session_id, admission.graph_digest, admission.schedule_digest) != (
            commitment.session_id, commitment.graph_fingerprint, commitment.schedule_digest,
        ):
            raise SharedMPCError("private vocabulary single opening lacks peer-bound admission")
        slots = {slot.operation_id: slot for slot in admission.slots}
        for comparison in self.boolean_comparison_slots(operation):
            if comparison.operation_id in slots:
                raise SharedMPCError("private vocabulary Boolean comparison overlaps floor admission")
            comparison.check(party)
        split_methods = _TWO_EXCHANGE_SPLIT_METHODS if self.packed_split_two_exchange else (PACKED_SPLIT_METHOD,)
        for level, (name, shape, bits) in enumerate(self._comparison_geometry(operation)):
            if level < self.boolean_selector_levels:
                continue
            slot = slots.get(name)
            if level < self.split_selector_levels:
                dense = slot is not None and slot.method == DENSE_SPLIT_TWO_EXCHANGE_METHOD
                low_bits = dense_split_widths(bits)[0] if dense else bits // 2
                if (slot is None or slot.method not in split_methods
                        or (slot.shape, slot.bits, slot.low_bits) != (shape, bits, low_bits)):
                    raise SharedMPCError("private vocabulary split comparison differs from admission")
                source._require_wide(name, shape, bits)
                if (prod(shape) > party.max_opening_elements
                        or _split_payload_bytes(
                            source.session_id, name, source.party, shape, two_exchange=self.packed_split_two_exchange,
                            dense_tables=dense,
                        ) > peer.max_payload_bytes):
                    raise SharedMPCError("private vocabulary comparison exceeds peer opening limits")
                continue
            mask = source._direct.get(name)
            comparison = None if mask is None else mask._comparison_table
            if (
                slot is None or (slot.shape, slot.bits, slot.low_bits) != (shape, bits, 0)
                or slot.method not in _ARITHMETIC_DCF_METHODS
                or not source.uses_direct_comparison(name)
                or mask is None or (mask.value.shape, mask.bits) != (shape, bits)
                or not isinstance(comparison, ArithmeticComparisons) or comparison.nbytes == 0
            ):
                raise SharedMPCError("private vocabulary single-opening comparison material is incomplete")
            if prod(shape) > party.max_opening_elements or ring_opening_payload_bytes(
                source.session_id, name, source.party, shape, multiply=False,
            ) > peer.max_payload_bytes:
                raise SharedMPCError("private vocabulary comparison exceeds peer opening limits")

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

    def check_winner_move_material(self, party: SharedComputeParty, operation: str) -> None:
        """Preflight every lookup and product before entering the opt-in selector."""
        if not (self.parallel_winner_moves or self.boolean_selector_levels):
            return
        for slot in self.winner_move_lookup_slots(operation):
            party.check_indexed_lookup(slot)
        _, products = self.schedule(operation)
        for name, shape in products.items():
            triple = party.preprocessing._triples.get(name)
            if triple is None or (triple.triple_id, triple.shape) != (name, shape):
                if self.boolean_selector_levels:
                    raise SharedMPCError("private vocabulary Boolean selector move material is incomplete")
                raise SharedMPCError("private vocabulary winner move material is incomplete")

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
            fast = None
            if self.single_opening:
                self.check_single_opening(party, operation)
            elif self.algorithm == "radix_fss":
                fast = party.preprocessing
                if not isinstance(fast, FastVocabularyInventory):
                    raise SharedMPCError("private vocabulary lacks admitted radix FSS comparisons")
                fast_slots = self.comparison_slots(operation)
                fast.check_comparisons(party, fast_slots)
            else:
                slots = {slot.operation_id: (slot.shape, slot.bits) for slot in admission.slots}
                if any(slots.get(name) != (shape, bits) for name, shape, bits in floors):
                    raise SharedMPCError("private vocabulary comparisons differ from session admission")
            self.check_move_budget(
                operation, session_id=runtime.session_id, max_opening_elements=party.max_opening_elements,
                max_payload_bytes=peer.max_payload_bytes,
            )
            self.check_winner_move_material(party, operation)
            await peer.handshake()

            def share(name: str, values: np.ndarray, scale: int = 1) -> SharedTensor:
                return SharedTensor(runtime.session_id, name, runtime.party, np.ascontiguousarray(values), scale)

            scores = logits.values.reshape(-1, 1)
            ids = (np.arange(self.candidates, dtype=np.uint64) if self.original_ids is None
                   else np.asarray(self.original_ids, dtype=np.uint64))
            compact = self._compact_records
            public_fields = [ids[:, None], self.embeddings.view(np.uint64)]
            if self.projected_embeddings is not None:
                public_fields.append(self.projected_embeddings.view(np.uint64))
            compressed = None
            if self.compressed_moves:
                compressed = CompressedVocabularyMoves(party, self._move_layout, public_fields)
            elif compact:
                public_left = np.array([1, 0], dtype=np.uint64)
                public_right = np.array([0, 1], dtype=np.uint64)
            else:
                public = np.concatenate(public_fields, axis=1)
                public_left, public_right = public[::2], public[1::2]
            boolean_slots = self.boolean_comparison_slots(operation)
            for level, (compare, _, bits) in enumerate(self._comparison_geometry(operation)[:self._binary_levels]):
                move = f"{operation}.{level}.move"
                left, right = scores[::2], scores[1::2]
                # Each left subtree precedes its right sibling. Strict comparison
                # therefore preserves the lowest index on ties at every level.
                # With single opening, widen the public floor divisor only:
                # the original signed difference still floors to -1 or 0.
                difference = left - right
                if level < len(boolean_slots):
                    choose_right = await boolean_slots[level].run(party, share(compare, difference))
                else:
                    diff = share(compare, difference, 1 << bits)
                    if fast is None:
                        sign = await party.truncate(diff, compare, bits=bits, signed_bound=self._difference_bound(bits))
                    else:
                        sign = await fast.floor(party, diff, fast_slots[level], signed_bound=2 * self.logit_bound)
                    choose_right = runtime.mul_public(sign, -1, f"{move}.choice")
                if compressed is not None:
                    scores = await compressed.move(level, choose_right, scores, move)
                    continue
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
                _, columns = products[move]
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

            if compressed is not None:
                records = await compressed.finish(operation)
            else:
                for stage in self._winner_moves(operation):
                    scores, records = await stage.execute(party, scores, records, self.logit_bound)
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
