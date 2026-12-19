"""Sustained private binary feedback on one preadmitted party session."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .shared_attention_reuse import PrefixAttentionRows
from .shared_embedding_precompute import _PublicEmbeddingPrecompute
from .shared_feedback import (
    BinaryFeedbackPlan,
    _feedback_embedding,
    _feedback_head,
    _feedback_share,
    _public_candidates,
    _select_feedback,
)
from .shared_layer import NetworkSharedLayer
from .shared_lookup_compact import _PublicFeedbackScores
from .shared_mpc import SharedMPCError, SharedTensor
from .shared_party import SharedComputeParty
from .shared_periodic import _certify_periodic_feedback, _PeriodicLayer, _require_repeated
from .shared_prefix import NetworkSharedPrefixAttention, PREFIX_ROWS
from .shared_qkv_bounds import certify_feedback_rows
from .shared_qkv_projection import CandidateQKV
from .shared_score_fusion import ScoreFloorFusion
from .shared_session import SessionStatus


@dataclass(frozen=True, slots=True)
class SustainedFeedbackPlan:
    """One shared prompt, then greedy generation with persistent selected KV."""

    feedback: BinaryFeedbackPlan
    decisions: int = 16
    lookahead: bool = True
    compact_lookups: bool = False
    precompute_embeddings: bool = False
    aggregate_equal_scores: bool = False
    prune_certified_qk: bool = False
    lane_repeats: int = 1
    precompute_layer: bool = False
    _layer_tables: tuple[_PublicEmbeddingPrecompute | None, ...] = field(init=False, default=(), repr=False)
    _embedding_precompute: _PublicEmbeddingPrecompute | None = field(init=False, default=None, repr=False)
    _candidate_qkv: tuple[CandidateQKV | None, ...] = field(init=False, default=(), repr=False)
    _periodic_layers: tuple[_PeriodicLayer, ...] = field(init=False, default=(), repr=False)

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
        if type(self.precompute_embeddings) is not bool or (self.precompute_embeddings and not self.lookahead):
            raise SharedMPCError("public embedding precomputation requires two-decision lookahead")
        if type(self.aggregate_equal_scores) is not bool or (self.aggregate_equal_scores and not self.compact_lookups):
            raise SharedMPCError("equal score aggregation requires compact lookups")
        if type(self.prune_certified_qk) is not bool or (self.prune_certified_qk and not self.compact_lookups):
            raise SharedMPCError("certified QK pruning requires compact lookups")
        if type(self.lane_repeats) is not int or self.lane_repeats < 1 or self.lane_repeats & (self.lane_repeats - 1):
            raise SharedMPCError("periodic decoder lane repeats must be a positive power of two")
        if self.lane_repeats > 1:
            feedback, periodic = _certify_periodic_feedback(self.feedback, self.lane_repeats)
            object.__setattr__(self, "feedback", feedback)
            object.__setattr__(self, "_periodic_layers", periodic)
        project_candidates = (
            self.precompute_embeddings and self.aggregate_equal_scores
            and len(self.feedback.layers) >= 2 and self.feedback.layers[1].attention.compact_qkv
            and self.feedback.layers[0].attention.probability_method == "floor"
        )
        if type(self.precompute_layer) is not bool or (self.precompute_layer and not project_candidates):
            raise SharedMPCError("layer precomputation requires compact candidate QKV and grouped embedding scores")
        project_candidates = project_candidates and self.decisions > self.step_width
        if project_candidates and self.lane_repeats == 1:
            # Freeze the same public matrices and norm vectors that the certificate evaluates.
            feedback, _ = _certify_periodic_feedback(self.feedback, 1)
            object.__setattr__(self, "feedback", feedback)
        if self.precompute_embeddings and self.decisions > self.step_width:
            projected = _PublicEmbeddingPrecompute.compile(self.feedback.embeddings, self.feedback.layers[0])
            object.__setattr__(self, "_embedding_precompute", projected)
            if project_candidates:
                scores = _PublicFeedbackScores.certify(self.feedback, aggregate_equal_scores=True)
                if scores is not None:
                    first, second = self.feedback.layers[:2]
                    certificates, tables = certify_feedback_rows(
                        first, second, self.decisions, projected, scores, precompute_layer=self.precompute_layer,
                    )
                    object.__setattr__(self, "_candidate_qkv", certificates)
                    object.__setattr__(self, "_layer_tables", tables)

    def _layer_table(self, start: int) -> _PublicEmbeddingPrecompute | None:
        return self._layer_tables[start // 2] if self._layer_tables else None

    @property
    def step_width(self) -> int:
        return 2 if self.lookahead else 1

    @property
    def prompt_width(self) -> int:
        return self.feedback.embeddings.shape[1] // self.lane_repeats

    def encode_prompt(self, prompt: np.ndarray) -> np.ndarray:
        """Validate a periodic plaintext prompt before sharing its representatives."""
        if self.lane_repeats == 1:
            return prompt
        bound = self.feedback.layers[0].input_bound
        if (not isinstance(prompt, np.ndarray) or prompt.shape != (1, 1, self.feedback.embeddings.shape[1])
                or prompt.dtype.kind not in "iu"):
            raise SharedMPCError("periodic decoder prompt differs from the admitted integer shape")
        prompt = prompt.copy()
        if int(prompt.min()) < -bound or int(prompt.max()) > bound:
            raise SharedMPCError("periodic decoder prompt differs from the admitted shape or signed bound")
        _require_repeated(prompt, self.lane_repeats)
        return np.ascontiguousarray(prompt[..., :self.prompt_width])

    def _commit_operation(self, stop: int) -> str:
        precomputed = self._embedding_precompute
        if precomputed is not None and stop == self.step_width:
            # The first commit admits the public table before its output bit
            # can be used for the first specialized step.
            return f"commit.{stop}.embedding.{precomputed.fingerprint}"
        table = self._layer_table(stop - self.step_width)
        if table is not None:
            return f"commit.{stop}.layer.{table.fingerprint}"
        return f"commit.{stop}"

    def schedule(self, *, lookup_stages: list | None = None):
        """Ordered per-step floor and product schedules; preissue every step together."""
        public_scores = _PublicFeedbackScores.certify(
            self.feedback, aggregate_equal_scores=self.aggregate_equal_scores,
        ) if self.compact_lookups else None
        stages = []
        for start in range(0, self.decisions, self.step_width):
            stop = start + self.step_width
            floors, products = [], {}
            lookups = [] if lookup_stages is not None else None
            table = self._layer_table(start)
            for index, layer in enumerate(self.feedback.layers):
                if index == 0 and table is not None:
                    continue
                first_lookup = len(lookups) if lookups is not None else 0
                preprojected = index == int(table is not None) and start > 0 and self._embedding_precompute is not None
                shifts, pairs = layer.schedule(
                    f"layer{index}", start, stop, batch=self.step_width, shared_prefix=self.lookahead,
                    lookups=lookups, preprojected_qkv=preprojected, compact_reciprocal=self.compact_lookups,
                    _periodic=self._periodic_layers[index] if self._periodic_layers else None,
                    qkv_constants=self._candidate_qkv[start // 2] if index == 1 and self._candidate_qkv else None,
                )
                if index == 0 and start and public_scores is not None and lookups is not None:
                    for ordinal in range(first_lookup, len(lookups)):
                        slot = lookups[ordinal]
                        if isinstance(slot, ScoreFloorFusion):
                            lookups[ordinal] = public_scores.slot(slot)
                    layout = PrefixAttentionRows(stop)
                    if self.prune_certified_qk:
                        pairs = layout.prune_qk_schedule(
                            pairs, prefix=f"layer{index}.{stop}.attention", heads=layer.attention.query_heads,
                            width=layer.attention.width, key_tile_size=layer.attention.key_tile_size,
                        )
                    group = public_scores.group(layout)
                    if group is not None:
                        shifts, pairs = group.schedule(
                            shifts, pairs, prefix=f"layer{index}.{stop}.attention",
                            width=layer.attention.width, key_tile_size=layer.attention.key_tile_size,
                        )
                floors.extend(shifts)
                products.update(pairs)
            rows = PREFIX_ROWS if self.lookahead else (1, 1)
            floors.append((f"head.{stop}", (*rows, 1), self.feedback.score_bound.bit_length()))
            if self.lookahead:
                products[self._commit_operation(stop)] = (1, 1 + (self.feedback.selection_width - 1) // 2)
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
        self.party, self._plan = party, plan
        self._layers = tuple(
            NetworkSharedLayer(
                party, layer, prefix=f"layer{index}", batch=plan.step_width,
                shared_prefix=plan.lookahead, resident_prefix=plan.lookahead,
                _periodic=plan._periodic_layers[index] if plan._periodic_layers else None,
            )
            for index, layer in enumerate(plan.feedback.layers)
        )
        if plan.compact_lookups:
            scores = _PublicFeedbackScores.certify(plan.feedback, aggregate_equal_scores=plan.aggregate_equal_scores)
            for index, layer in enumerate(self._layers):
                assert isinstance(layer.attention, NetworkSharedPrefixAttention)
                if plan.prune_certified_qk and index == 0 and scores is not None:
                    layer.attention._bind_compact_lookups(scores, prune_certified_qk=True)
                else:
                    layer.attention._bind_compact_lookups(scores if index == 0 else None)
            if plan._candidate_qkv:
                self._layers[1].attention._bind_candidate_qkv(plan._candidate_qkv)
        self._position = 0
        self._next_token: SharedTensor | None = None
        self._busy = self._retired = False

    @property
    def plan(self) -> SustainedFeedbackPlan:
        return self._plan

    @property
    def position(self) -> int:
        return self._position

    @property
    def projected_rows(self) -> tuple[int, ...]:
        return tuple(layer.attention.projected_rows for layer in self._layers)

    def cancel(self) -> None:
        self._next_token = None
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
            projected = None
            first_layer = 0
            if self.position == 0:
                if (prompt is None or prompt.shape != (1, 1, self.plan.prompt_width)
                        or prompt.scale != feedback.layers[0].attention.scale):
                    raise SharedMPCError("sustained feedback needs one initial prompt share")
                self.party.runtime._check(prompt)
                hidden = self.plan._periodic_layers[0].expand(prompt) if self.plan._periodic_layers else prompt
            else:
                if prompt is not None or self._next_token is None:
                    raise SharedMPCError("continued feedback must use resident history")
                token, self._next_token = self._next_token, None
                precomputed = self.plan._embedding_precompute
                if precomputed is None:
                    hidden = _feedback_embedding(self.party, feedback, token)
                else:
                    hidden, projected = precomputed.share_rows(self.party.runtime, token)
                    table = self.plan._layer_table(self.position)
                    if table is not None:
                        first = self._layers[0]
                        first.attention._stage_precomputed_kv(
                            projected, position=self.position, hidden_bound=first.plan.bounds[0],
                        )
                        hidden, projected = table.share_rows(self.party.runtime, token)
                        first_layer = 1
            stop = self.position + self.plan.step_width
            if self.plan.lookahead and projected is None:
                rows = np.concatenate((hidden.values, _public_candidates(self.party, feedback)[None]), axis=1)
                hidden = _feedback_share(self.party, "branches", rows, hidden.scale)
            for index, layer in enumerate(self._layers[first_layer:]):
                if index == 0 and projected is not None:
                    hidden = await layer._run(hidden, position=self.position, preprojected_qkv=projected)
                else:
                    hidden = await layer.run(hidden, position=self.position)
            decisions = await _feedback_head(self.party, feedback, hidden, f"head.{stop}")
            if self.plan.lookahead:
                tokens = await self._commit_pair(decisions, stop)
            else:
                tokens = decisions.values.reshape(1, 1)
            self._require_active()
            if stop < self.plan.decisions:
                # The returned token tensor must not alias resident state.
                self._next_token = _feedback_share(self.party, "next_token", tokens[:, -1:, None].copy())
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
            self.party, first, decisions.values[0, 1:], branches, self.plan._commit_operation(stop),
        )
        committed = [
            _feedback_share(self.party, tensor.tensor_id, values, tensor.scale)
            for tensor, values in zip(staged, selected, strict=True)
        ]
        for cache, key, value in zip(attention, committed[::2], committed[1::2], strict=True):
            cache.commit(key, value)
        return np.concatenate((first, second), axis=1)
