"""Mixed-arity private vocabulary tournaments using existing exact floors."""

from dataclasses import dataclass, fields, replace
from math import prod

import numpy as np

from .shared_mpc import SharedMPCError, SharedTensor, ring_opening_payload_bytes
from .shared_output import TokenShare
from .shared_vocabulary import PrivateVocabularyPlan, VocabularySelection
from .shared_vocabulary_feedback import VocabularyFeedbackPlan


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

    def move_shape(self, compact: bool, record_width: int) -> tuple[int, int]:
        alternatives = self.arity - 1
        score_words = alternatives * int(not self.final)
        if self.span == 1:
            return self.groups, score_words
        record_words = self.arity * self.span if compact else alternatives * record_width
        return self.groups, score_words + record_words


@dataclass(frozen=True, slots=True, eq=False)
class MixedArityVocabularyPlan(PrivateVocabularyPlan):
    """Select across adjacent groups without opening scores, ranks or winners.

    One batched signed-difference floor produces all pair outcomes in a group.
    A short signed floor on each non-last lane's loss count minus one selects
    the unique unbeaten lane; the remaining indicator is affine. Binary
    groups use their comparison directly. Groups preserve stock first-row tie
    semantics, including repeated original IDs in an ordered roster.
    """

    arities: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        PrivateVocabularyPlan.__post_init__(self)
        if not self.single_opening or self.compressed_moves or self.parallel_winner_moves:
            raise SharedMPCError("mixed arity requires the wide selector and ordinary record moves")
        arities = self.arities
        if (
            type(arities) is not tuple or not 1 <= len(arities) <= 10
            or any(type(arity) is not int or arity not in (2, 4, 8, 16, 32) for arity in arities)
            or prod(arities) != self.candidates
            or self.split_selector_levels > len(arities)
        ):
            raise SharedMPCError("mixed arity must cover the ordered roster with a bounded split prefix")

    def graph_fields(self) -> dict:
        return PrivateVocabularyPlan.graph_fields(self) | {"arity_rank_tournament": self.arities}

    def _levels(self, operation: str) -> tuple[_Level, ...]:
        if not isinstance(operation, str) or not operation or len(operation.encode()) > 96:
            raise SharedMPCError("private vocabulary operation prefix is invalid")
        span = 1
        levels = []
        for index, arity in enumerate(self.arities):
            levels.append(_Level(f"{operation}.{index}", self.candidates // span, arity, span,
                                 self._comparison_bits(index)))
            span *= arity
        return tuple(levels)

    def _comparison_geometry(self, operation: str) -> list[tuple[str, tuple[int, int], int]]:
        # Keep this geometry separate from rank floors: the inherited split
        # prefix and wide sign-mask preflight apply to pair comparisons only.
        return [level.compare for level in self._levels(operation)]

    def schedule(self, operation: str) -> tuple[list[tuple[str, tuple[int, ...], int]], dict[str, tuple[int, ...]]]:
        floors, products = [], {}
        for level in self._levels(operation):
            floors.append(level.compare)
            if level.arity > 2:
                floors.append(level.rank)
            shape = level.move_shape(self._compact_records, self._record_width)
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
                    lanes = np.eye(level.arity, dtype=np.uint64)
                    incidence = lanes[earlier] - lanes[later]
                    losses = losses_earlier @ incidence[:, :-1]
                    losses += public_one * (np.arange(level.arity - 1, dtype=np.uint64) - np.uint64(1))
                    prefix = await negative(losses, level.rank, max(1, level.arity - 2))
                weights = np.concatenate((prefix, public_one - prefix.sum(axis=1, keepdims=True)), axis=1)
                scores, records = await self._move_group(party, level, weights, scores, records, compact, share)
                if level.span == 1:
                    records = weights if compact else project(weights)

            if compact:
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
            records = products if compact else child_records[:, -1] + products.reshape(
                level.groups, level.arity - 1, self._record_width,
            ).sum(axis=1)
        return scores, records


def mixed_arity_vocabulary_plan(
    plan: VocabularyFeedbackPlan, arities: tuple[int, ...], *, split_selector_levels: int,
    packed_split_two_exchange: bool = False,
) -> VocabularyFeedbackPlan:
    """Retain stock feedback, projection precompute, lookup, KV and graph binding."""
    stock = plan.vocabulary
    values = {field.name: getattr(stock, field.name) for field in fields(PrivateVocabularyPlan)}
    values["split_selector_levels"] = split_selector_levels
    values["packed_split_two_exchange"] = packed_split_two_exchange
    return replace(plan, vocabulary=MixedArityVocabularyPlan(**values, arities=arities))
