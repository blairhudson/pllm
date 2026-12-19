"""Mixed-arity private vocabulary tournaments using existing exact floors."""

from dataclasses import dataclass, fields, replace
from math import prod

import numpy as np

from .shared_indexed import IndexedLookup, IndexedTableRow
from .shared_mpc import SharedMPCError, SharedTensor, ring_opening_payload_bytes
from .shared_output import TokenShare
from .shared_vocabulary import PrivateVocabularyPlan, VocabularySelection
from .shared_vocabulary_feedback import VocabularyFeedbackPlan
from .shared_vocabulary_moves import complete_vocabulary_weights


@dataclass(frozen=True, slots=True)
class _Level:
    name: str
    inputs: int
    arity: int
    span: int
    comparison_bits: int

    @property
    def groups(self) -> int:
        return self.inputs // self.arity

    @property
    def final(self) -> bool:
        return self.groups == 1

    @property
    def compare(self) -> tuple[str, tuple[int, int], int]:
        pairs = self.arity * (self.arity - 1) // 2
        return f"{self.name}.compare", (self.groups, pairs), self.comparison_bits

    @property
    def rank(self) -> tuple[str, tuple[int, int], int]:
        return f"{self.name}.rank", (self.groups, self.arity - 1), (self.arity - 1).bit_length()

    @property
    def rank_lookup(self) -> IndexedLookup:
        name, shape, _ = self.rank
        # A loss count is in [0, arity - 1], before the floor's subtraction
        # of one. The only winning count is zero.
        row = IndexedTableRow(0, (1,) + (0,) * (self.arity - 1))
        lanes = prod(shape)
        return IndexedLookup(name, (1, 1, lanes, 1), 1, 1, (row,) * lanes)

    def move_shape(self, compact: bool, record_width: int, *, affine: bool) -> tuple[int, int]:
        alternatives = self.arity - 1
        score_words = alternatives * int(not self.final)
        if self.span == 1:
            return self.groups, score_words
        record_words = self.arity * (self.span - int(affine)) if compact else alternatives * record_width
        return self.groups, score_words + record_words


@dataclass(frozen=True, slots=True, eq=False)
class MixedArityVocabularyPlan(PrivateVocabularyPlan):
    """Select across adjacent groups without opening scores, ranks or winners.

    One batched signed-difference floor produces all pair outcomes in a group.
    A short signed floor or fixed-round indexed lookup selects the unique
    unbeaten lane; its last indicator is affine. Binary groups use their
    comparison directly. Explicit split indices may select non-prefix stages.
    Affine moves carry one fewer word per compact record and can project the
    final child records before moving them when fewer words need opening.
    Groups preserve first-row ties, including repeated original IDs.
    """

    arities: tuple[int, ...] = ()
    split_level_indices: tuple[int, ...] | None = None
    indexed_ranks: bool = False
    affine_moves: bool = False

    def __post_init__(self) -> None:
        PrivateVocabularyPlan.__post_init__(self)
        if (not self.single_opening or self.compressed_moves or self.parallel_winner_moves
                or self.boolean_selector_levels):
            raise SharedMPCError("mixed arity requires the wide selector and ordinary record moves")
        arities = self.arities
        if (
            type(arities) is not tuple or not 1 <= len(arities) <= 10
            or any(type(arity) is not int or arity not in (2, 4, 8, 16, 32) for arity in arities)
            or prod(arities) != self.candidates
            or self.split_selector_levels > len(arities)
        ):
            raise SharedMPCError("mixed arity must cover the ordered roster with a bounded split prefix")
        indices = self.split_level_indices
        if indices is not None and (
            type(indices) is not tuple or len(indices) != self.split_selector_levels
            or any(type(i) is not int or not 0 <= i < len(arities) for i in indices)
            or any(left >= right for left, right in zip(indices, indices[1:]))
        ):
            raise SharedMPCError("mixed-arity split stages must be distinct ordered level indices")
        if type(self.indexed_ranks) is not bool or type(self.affine_moves) is not bool:
            raise SharedMPCError("mixed-arity rank and affine move options must be boolean")

    def graph_fields(self) -> dict:
        graph = PrivateVocabularyPlan.graph_fields(self) | {"arity_rank_tournament": self.arities}
        if self.split_level_indices is not None:
            graph["arity_split_levels"] = self.split_level_indices
        if self.indexed_ranks:
            graph["arity_rank_lookup"] = True
        if self.affine_moves:
            graph["arity_affine_moves"] = True
        return graph

    def _levels(self, operation: str) -> tuple[_Level, ...]:
        if not isinstance(operation, str) or not operation or len(operation.encode()) > 96:
            raise SharedMPCError("private vocabulary operation prefix is invalid")
        span = 1
        levels = []
        for index, arity in enumerate(self.arities):
            # The stock width chooses by split position; an explicit layout
            # assigns split encodings independently of execution order.
            split_position = index
            if self.split_level_indices is not None:
                split_position = 0 if index in self.split_level_indices else self.split_selector_levels
            levels.append(_Level(f"{operation}.{index}", self.candidates // span, arity, span,
                                 self._comparison_bits(split_position)))
            span *= arity
        return tuple(levels)

    def _comparison_geometry(self, operation: str) -> list[tuple[str, tuple[int, int], int]]:
        # The inherited admission adapter expects split slots first. The
        # execution schedule still follows adjacent groups in original order.
        levels = self._levels(operation)
        split = self.split_level_indices
        if split is not None:
            levels = tuple(levels[i] for i in split) + tuple(level for i, level in enumerate(levels) if i not in split)
        return [level.compare for level in levels]

    def _move_compact(self, level: _Level) -> bool:
        if self.affine_moves and level.final and level.span > 1:
            compact_words = level.arity * (level.span - 1)
            field_words = (level.arity - 1) * self._record_width
            return self._compact_records and compact_words <= field_words
        return self._compact_records

    def winner_move_lookup_slots(self, operation: str) -> tuple[IndexedLookup, ...]:
        """Bind fixed one-exchange rank indicators to the stock lookup inventory."""
        if not self.indexed_ranks:
            return ()
        return tuple(level.rank_lookup for level in self._levels(operation) if level.arity > 2)

    def schedule(self, operation: str) -> tuple[list[tuple[str, tuple[int, ...], int]], dict[str, tuple[int, ...]]]:
        floors, products = [], {}
        for level in self._levels(operation):
            floors.append(level.compare)
            if level.arity > 2 and not self.indexed_ranks:
                floors.append(level.rank)
            shape = level.move_shape(self._move_compact(level), self._record_width, affine=self.affine_moves)
            if shape[1]:
                products[f"{level.name}.move"] = shape
        return floors, products

    def check_single_opening(self, party, operation: str) -> None:
        PrivateVocabularyPlan.check_single_opening(self, party, operation)
        source = party.preprocessing
        runtime, peer = party.runtime, party.peer
        admission = {slot.operation_id: slot for slot in source.wide_admission.slots}
        _, products = self.schedule(operation)
        for level in self._levels(operation):
            if level.arity == 2:
                continue
            if self.indexed_ranks:
                party.check_indexed_lookup(level.rank_lookup)
                continue
            name, shape, bits = level.rank
            slot = admission.get(name)
            if slot is None or (slot.shape, slot.bits, slot.low_bits) != (shape, bits, 0):
                raise SharedMPCError("mixed-arity rank differs from admission")
            if source.uses_direct_comparison(name):
                mask = source._direct.get(name)
                if (mask is None or (mask.value.shape, mask.bits) != (shape, bits)
                        or mask._comparison_table is None or not mask._comparison_table.nbytes):
                    raise SharedMPCError("mixed-arity rank material is incomplete")
            else:
                source.preflight_fss_truncation(runtime.session_id, name, shape, runtime.party, bits)
            if prod(shape) > party.max_opening_elements or ring_opening_payload_bytes(
                runtime.session_id, name, runtime.party, shape, multiply=False,
            ) > peer.max_payload_bytes:
                raise SharedMPCError("mixed-arity rank exceeds peer opening limits")
        for name, shape in products.items():
            triple = source._triples.get(name)
            if triple is None or (triple.triple_id, triple.shape) != (name, shape):
                raise SharedMPCError("mixed-arity move material is incomplete")

    async def select(self, party, logits: SharedTensor, operation: str) -> VocabularySelection:
        runtime, peer = party.runtime, party.peer

        def share(name, values, scale=1):
            return SharedTensor(runtime.session_id, name, runtime.party, np.ascontiguousarray(values), scale)

        async def negative(values, slot, bound):
            name, _, bits = slot
            result = await party.truncate(share(name, values, 1 << bits), name, bits=bits, signed_bound=bound)
            return -result.values

        try:
            runtime._check(logits)
            if logits.shape != (1, self.candidates):
                raise SharedMPCError("private vocabulary needs one complete logit share row")
            self.check_single_opening(party, operation)
            self.check_move_budget(
                operation, session_id=runtime.session_id, max_opening_elements=party.max_opening_elements,
                max_payload_bytes=peer.max_payload_bytes,
            )
            await peer.handshake()
            public_one = np.uint64(runtime.party == 0)
            public_fields = [
                np.asarray(range(self.candidates) if self.original_ids is None else self.original_ids,
                           dtype=np.uint64)[:, None],
                self.embeddings.view(np.uint64),
            ]
            if self.projected_embeddings is not None:
                public_fields.append(self.projected_embeddings.view(np.uint64))

            def project(weights):
                return np.concatenate([
                    (weights[:, None, :] @ table.reshape(*weights.shape, -1))[:, 0, :]
                    for table in public_fields
                ], axis=1)

            scores, records = logits.values, None
            compact = self._compact_records
            for level in self._levels(operation):
                scores = scores.reshape(level.groups, level.arity)
                earlier, later = np.triu_indices(level.arity, k=1)
                losses_earlier = await negative(
                    scores[:, earlier] - scores[:, later], level.compare, self._difference_bound(level.comparison_bits),
                )
                if level.arity == 2:
                    prefix = public_one - losses_earlier
                else:
                    # Strict loss for the earlier lane; its complement is a
                    # loss for the later lane. All sums stay party-local.
                    losses = np.broadcast_to(public_one * np.arange(level.arity, dtype=np.uint64), scores.shape).copy()
                    np.add.at(losses.T, earlier, losses_earlier.T)
                    np.subtract.at(losses.T, later, losses_earlier.T)
                    losses = losses[:, :-1]
                    if self.indexed_ranks:
                        slot = level.rank_lookup
                        prefix = (await party.lookup_indexed(
                            share(slot.operation_id, losses.reshape(slot.shape)), slot,
                        )).values.reshape(losses.shape)
                    else:
                        prefix = await negative(losses - public_one, level.rank, max(1, level.arity - 2))
                weights = complete_vocabulary_weights(prefix, public_one)
                move_compact = self._move_compact(level)
                if compact and not move_compact:
                    records = project(complete_vocabulary_weights(records, public_one))
                    compact = False
                scores, records = await self._move_group(party, level, weights, scores, records, compact, share)
                if level.span == 1:
                    records = (prefix if self.affine_moves else weights) if compact else project(weights)

            if compact:
                if self.affine_moves:
                    records = complete_vocabulary_weights(records, public_one)
                records = project(records)
            token = TokenShare(
                runtime.session_id, operation, bytes.fromhex(peer.state.commitment.digest),
                peer.state.channel_id, runtime.party, int(records[0, 0]),
            )
            end = 1 + self.embeddings.shape[1]
            embedding = share(f"{operation}.embedding", records[None, :, 1:end], self.embedding_scale)
            projection = None if self.projected_embeddings is None else share(
                f"{operation}.qkv", records[None, :, end:], self.embedding_scale,
            )
            return VocabularySelection(token, embedding, projection)
        except BaseException as exc:
            peer.state.abort(f"mixed-arity vocabulary selection failed: {type(exc).__name__}")
            party.preprocessing.cancel()
            raise

    async def _move_group(self, party, level, weights, scores, records, compact, share):
        name = f"{level.name}.move"
        prefix = weights[:, :-1]
        choices, operands = [], []
        if not level.final:
            choices.append(prefix)
            operands.append(scores[:, :-1] - scores[:, -1:])
        if records is not None:
            child_records = records.reshape(level.groups, level.arity, -1)
            if compact:
                # Child records have disjoint public supports. Gate each
                # support once, instead of broadcasting full padded records.
                choices.append(np.broadcast_to(weights[:, :, None], child_records.shape))
                operands.append(child_records)
            else:
                delta = child_records[:, :-1] - child_records[:, -1:]
                choices.append(np.broadcast_to(prefix[:, :, None], delta.shape))
                operands.append(delta)
        if not operands:
            return scores, records
        products = (await party.multiply(
            share(f"{name}.choice", np.concatenate([x.reshape(level.groups, -1) for x in choices], axis=1)),
            share(f"{name}.delta", np.concatenate([x.reshape(level.groups, -1) for x in operands], axis=1)), name,
        )).values
        if not level.final:
            score_products, products = np.split(products, [level.arity - 1], axis=1)
            scores = scores[:, -1] + score_products.sum(axis=1)
        if records is not None:
            if compact and self.affine_moves:
                # Each child record has total one. After gating, its total
                # is the corresponding winner weight, already available here.
                gated = products.reshape(child_records.shape)
                complete = complete_vocabulary_weights(gated, weights[:, :, None])
                records = complete.reshape(level.groups, -1)[:, :-1]
            elif compact:
                records = products
            else:
                records = child_records[:, -1] + products.reshape(
                    level.groups, level.arity - 1, self._record_width,
                ).sum(axis=1)
        return scores, records


def mixed_arity_vocabulary_plan(
    plan: VocabularyFeedbackPlan, arities: tuple[int, ...], *, split_selector_levels: int,
    packed_split_two_exchange: bool = False, split_level_indices: tuple[int, ...] | None = None,
    indexed_ranks: bool = False, affine_moves: bool = False,
) -> VocabularyFeedbackPlan:
    """Retain stock feedback, projection precompute, lookup, KV and graph binding."""
    stock = plan.vocabulary
    values = {field.name: getattr(stock, field.name) for field in fields(PrivateVocabularyPlan)}
    values["split_selector_levels"] = split_selector_levels
    values["packed_split_two_exchange"] = packed_split_two_exchange
    return replace(plan, vocabulary=MixedArityVocabularyPlan(
        **values, arities=arities, split_level_indices=split_level_indices,
        indexed_ranks=indexed_ranks, affine_moves=affine_moves,
    ))
