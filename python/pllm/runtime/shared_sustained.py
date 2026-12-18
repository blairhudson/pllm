"""Sustained private binary feedback on one preadmitted party session."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .shared_feedback import (
    BinaryFeedbackPlan,
    _feedback_embedding,
    _feedback_head,
    _feedback_share,
    _public_candidates,
    _select_feedback,
)
from .shared_indexed import IndexedLookup, IntervalIndexedLookup
from .shared_layer import NetworkSharedLayer
from .shared_lookup_compact import _PublicFeedbackScores
from .shared_mpc import SharedMPCError, SharedTensor
from .shared_party import SharedComputeParty
from .shared_prefix import NetworkSharedPrefixAttention, PREFIX_ROWS
from .shared_score_fusion import ScoreFloorFusion
from .shared_session import SessionStatus


@dataclass(frozen=True, slots=True)
class SustainedFeedbackPlan:
    """One shared prompt, then greedy generation with persistent selected KV."""

    feedback: BinaryFeedbackPlan
    decisions: int = 16
    lookahead: bool = True
    compact_lookups: bool = False

    def __post_init__(self) -> None:
        if (type(self.lookahead) is not bool or type(self.decisions) is not int
                or not 1 <= self.decisions <= min(p.capacity for p in self.feedback.layers)
                or self.decisions % self.step_width):
            raise SharedMPCError("sustained feedback decisions must fit capacity and complete steps")
        if type(self.compact_lookups) is not bool or (self.compact_lookups and (
            not self.lookahead or any(
                not layer.reuse_attention or layer.attention.score_method != "fusion"
                or layer.attention.reciprocal_method != "indexed"
                for layer in self.feedback.layers
            )
        )):
            raise SharedMPCError("compact lookups require reused prefix attention with fusion and indexed reciprocal")

    @property
    def step_width(self) -> int:
        return 2 if self.lookahead else 1

    def schedule(self, *, lookup_stages: list | None = None):
        """Ordered per-step floor and product schedules; preissue every step together."""
        public_scores = _PublicFeedbackScores.certify(self.feedback) if self.compact_lookups else None
        stages = []
        for start in range(0, self.decisions, self.step_width):
            stop = start + self.step_width
            floors, products = [], {}
            lookups = [] if lookup_stages is not None else None
            for index, layer in enumerate(self.feedback.layers):
                first_lookup = len(lookups) if lookups is not None else 0
                shifts, pairs = layer.schedule(
                    f"layer{index}", start, stop, batch=self.step_width, shared_prefix=self.lookahead,
                    lookups=lookups,
                )
                if self.compact_lookups and lookups is not None:
                    for ordinal in range(first_lookup, len(lookups)):
                        slot = lookups[ordinal]
                        if isinstance(slot, IndexedLookup):
                            lookups[ordinal] = IntervalIndexedLookup.from_dense(slot)
                        elif index == 0 and start and public_scores is not None and isinstance(slot, ScoreFloorFusion):
                            lookups[ordinal] = public_scores.slot(slot)
                floors.extend(shifts)
                products.update(pairs)
            rows = PREFIX_ROWS if self.lookahead else (1, 1)
            floors.append((f"head.{stop}", (*rows, 1), self.feedback.score_bound.bit_length()))
            if self.lookahead:
                products[f"commit.{stop}"] = (1, 1 + (self.feedback.selection_width - 1) // 2)
            stages.append((floors, products))
            if lookup_stages is not None:
                lookup_stages.append(tuple(lookups))
        return stages


class NetworkSustainedFeedback:
    """Execute the admitted schedule in order; only the first step takes input.

    Later steps derive their next shared input locally. Each lookahead step
    executes both candidates with fresh material and commits only selected KV.
    """

    def __init__(self, party: SharedComputeParty, plan: SustainedFeedbackPlan):
        self.party, self.plan = party, plan
        self._layers = tuple(
            NetworkSharedLayer(
                party, layer, prefix=f"layer{index}", batch=plan.step_width,
                shared_prefix=plan.lookahead, resident_prefix=plan.lookahead,
            )
            for index, layer in enumerate(plan.feedback.layers)
        )
        if plan.compact_lookups:
            scores = _PublicFeedbackScores.certify(plan.feedback)
            for index, layer in enumerate(self._layers):
                assert isinstance(layer.attention, NetworkSharedPrefixAttention)
                layer.attention._bind_compact_lookups(scores if index == 0 else None)
        self._position = 0
        self._next: SharedTensor | None = None
        self._busy = self._retired = False

    @property
    def position(self) -> int:
        return self._position

    @property
    def projected_rows(self) -> tuple[int, ...]:
        return tuple(layer.attention.projected_rows for layer in self._layers)

    def cancel(self) -> None:
        self._next = None
        self._retired = True
        for layer in self._layers:
            layer.attention.cancel()

    def _require_active(self) -> None:
        if self._retired or self.party.peer.state.status is not SessionStatus.ACTIVE:
            self.cancel()
            raise SharedMPCError("sustained feedback session is inactive")

    def cache_tensors(self) -> tuple[SharedTensor, ...]:
        """Copy only the selected, committed KV at a completed step boundary."""
        self._require_active()
        if self._busy:
            raise SharedMPCError("sustained feedback step is in flight")
        return tuple(tensor for layer in self._layers for tensor in layer.attention.cache_tensors())

    async def run(self, prompt: SharedTensor | None = None) -> SharedTensor:
        """Return one serial decision or two lookahead decisions as ring bit shares."""
        if self._busy:
            raise SharedMPCError("sustained feedback step is in flight")
        self._busy = True
        try:
            self._require_active()
            feedback = self.plan.feedback
            if self.position == self.plan.decisions:
                raise SharedMPCError("sustained feedback schedule is exhausted")
            if self.position == 0:
                if (prompt is None or prompt.shape != (1, 1, feedback.embeddings.shape[1])
                        or prompt.scale != feedback.layers[0].attention.scale):
                    raise SharedMPCError("sustained feedback needs one initial prompt share")
                self.party.runtime._check(prompt)
                hidden = prompt
            else:
                if prompt is not None or self._next is None:
                    raise SharedMPCError("continued feedback must use resident history")
                hidden = self._next
            stop = self.position + self.plan.step_width
            if self.plan.lookahead:
                rows = np.concatenate((hidden.values, _public_candidates(self.party, feedback)[None]), axis=1)
                hidden = _feedback_share(self.party, "branches", rows, hidden.scale)
            for layer in self._layers:
                hidden = await layer.run(hidden, position=self.position)
            decisions = await _feedback_head(self.party, feedback, hidden, f"head.{stop}")
            if self.plan.lookahead:
                tokens = await self._commit_pair(decisions, stop)
            else:
                tokens = decisions.values.reshape(1, 1)
            self._require_active()
            self._next = None
            if stop < self.plan.decisions:
                last = _feedback_share(self.party, "next_token", tokens[:, -1:, None])
                self._next = _feedback_embedding(self.party, feedback, last)
            self._position = stop
            return _feedback_share(self.party, f"tokens.{stop}", tokens)
        except BaseException:
            self.cancel()
            raise
        finally:
            self._busy = False

    async def _commit_pair(self, decisions: SharedTensor, stop: int) -> np.ndarray:
        attention = tuple(layer.attention for layer in self._layers)
        staged = []
        for cache in attention:
            assert isinstance(cache, NetworkSharedPrefixAttention)
            staged.extend(cache.candidate_tensors())
        branches = [tensor.values[:, :, 1:].transpose(2, 1, 0, 3) for tensor in staged]
        first = decisions.values[0, :1]
        second, selected = await _select_feedback(
            self.party, first, decisions.values[0, 1:], branches, f"commit.{stop}",
        )
        committed = [
            _feedback_share(self.party, tensor.tensor_id, values, tensor.scale)
            for tensor, values in zip(staged, selected, strict=True)
        ]
        for cache, key, value in zip(attention, committed[::2], committed[1::2], strict=True):
            cache.commit(key, value)
        return np.concatenate((first, second), axis=1)
