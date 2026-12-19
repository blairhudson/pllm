"""Party-local causal layout for one common row and two public candidates."""

from __future__ import annotations

import numpy as np

from .shared_attention import NetworkSharedAttention, SharedKVAttentionPlan, SharedKVCache, _local_tensor
from .shared_attention_reuse import PREFIX_ROWS, PrefixAttentionRows
from .shared_lookup_compact import _PublicFeedbackScores
from .shared_mpc import SharedMPCError, SharedTensor
from .shared_party import SharedComputeParty
from .shared_qkv_projection import CandidateQKV
from .shared_session import SessionStatus


class NetworkSharedPrefixAttention:
    """Attend over three projected rows, optionally reusing common-row attention."""

    def __init__(
        self, party: SharedComputeParty, plan: SharedKVAttentionPlan, *, prefix: str,
        maximum_tokens: int | None = None, reuse_attention: bool = False, _qkv_input_repeats: int = 1,
    ):
        if not prefix or (maximum_tokens is not None and (
            type(maximum_tokens) is not int or not 2 <= maximum_tokens <= plan.probability_scale
        )):
            raise SharedMPCError("shared prefix attention identity or capacity is invalid")
        if type(reuse_attention) is not bool or (reuse_attention and party.truncation_method == "probabilistic"):
            raise SharedMPCError("shared prefix attention reuse requires exact truncation")
        self.party, self.plan, self.prefix = party, plan, prefix
        self.reuse_attention = reuse_attention
        self.projected_rows = 0
        self._pending: tuple[SharedTensor, SharedTensor] | None = None
        self._cache = None if maximum_tokens is None else SharedKVCache(
            party.runtime.session_id, party.runtime.party, maximum_tokens,
        )
        self._kv_bound = 0
        self._kv_hidden_bound = 0
        self._busy = False
        self._compact_indexed = False
        self._public_feedback_scores: _PublicFeedbackScores | None = None
        self._prune_certified_qk = False
        self._candidate_qkv: tuple[CandidateQKV | None, ...] = ()
        self._qkv_input_repeats = _qkv_input_repeats

    def _bind_compact_lookups(
        self, scores: _PublicFeedbackScores | None, *, prune_certified_qk: bool = False,
    ) -> None:
        if self._compact_indexed or self.projected_rows or self._cache is None or not self.reuse_attention:
            raise SharedMPCError("compact lookups require an unused resident prefix")
        if type(prune_certified_qk) is not bool or (prune_certified_qk and scores is None):
            raise SharedMPCError("prompt QK pruning requires certified feedback scores")
        self._compact_indexed = True
        self._public_feedback_scores = scores
        self._prune_certified_qk = prune_certified_qk

    def _bind_candidate_qkv(self, certificates: tuple[CandidateQKV | None, ...]) -> None:
        if self._cache is None or self.projected_rows or self._candidate_qkv or not self.plan.compact_qkv:
            raise SharedMPCError("certified candidate QKV requires an unused compact resident prefix")
        self._candidate_qkv = certificates

    def _require_active(self) -> None:
        if self.party.peer.state.status is not SessionStatus.ACTIVE:
            self._clear()
            raise SharedMPCError("shared prefix attention session is inactive")

    def check_position(self, position: int) -> None:
        self._require_active()
        if (self._busy or self._pending is not None or type(position) is not int
                or position != (0 if self._cache is None else self._cache.length)
                or (self._cache is not None and position + 2 > self._cache.maximum_tokens)):
            raise SharedMPCError("shared prefix position is stale, pending or outside capacity")

    def candidate_tensors(self) -> tuple[SharedTensor, SharedTensor]:
        """Return staged [common, candidate zero, candidate one] KV shares."""
        self._require_active()
        if self._pending is None or self._busy:
            raise SharedMPCError("shared prefix attention cache is empty")
        key, value = self._pending
        return _local_tensor(key, key.tensor_id, key.values.copy()), _local_tensor(
            value, value.tensor_id, value.values.copy())

    def cache_tensors(self) -> tuple[SharedTensor, SharedTensor]:
        """Inspect committed history; the original one-shot layout has no commit API."""
        if self._cache is None:
            return self.candidate_tensors()
        self._require_active()
        if self._busy or self._pending is not None:
            raise SharedMPCError("shared prefix history has an unfinished step")
        key, value = self._cache.tensors()
        return _local_tensor(key, key.tensor_id, key.values.copy()), _local_tensor(
            value, value.tensor_id, value.values.copy())

    def commit(self, key: SharedTensor, value: SharedTensor) -> None:
        """Append the common row and the selected next row; leave old KV untouched."""
        try:
            if self._cache is None:
                raise SharedMPCError("one-shot shared prefix cannot commit resident history")
            pending = self.candidate_tensors()
            committed = []
            for tensor, selected in zip(pending, (key, value), strict=True):
                if (selected.shape != (*tensor.shape[:2], 1, tensor.shape[-1])
                        or selected.scale != tensor.scale or selected.session_id != tensor.session_id
                        or selected.party != tensor.party):
                    raise SharedMPCError("selected KV share differs from staged geometry or identity")
                committed.append(_local_tensor(
                    tensor, tensor.tensor_id, np.concatenate((tensor.values[:, :, :1], selected.values), axis=2),
                ))
            self._cache.append(*committed)
            self._pending = None
        except BaseException:
            self.cancel()
            raise

    def _clear(self) -> None:
        self._pending = None
        self._kv_bound = 0
        self._kv_hidden_bound = 0
        if self._cache is not None:
            self._cache.invalidate()

    def cancel(self) -> None:
        self._clear()
        self.party.peer.state.abort("shared prefix attention cancelled")
        self.party.preprocessing.cancel()

    async def run(self, hidden: SharedTensor, *, position: int = 0, hidden_bound: int) -> SharedTensor:
        return await self._run(hidden, position=position, hidden_bound=hidden_bound)

    async def _run(
        self, value: SharedTensor, *, position: int, hidden_bound: int, preprojected: bool = False,
    ) -> SharedTensor:
        self.check_position(position)
        if value.shape[:2] != PREFIX_ROWS or value.scale != self.plan.scale:
            raise SharedMPCError("shared prefix input geometry or scale is invalid")
        self._busy = True
        try:
            matrix = self.plan.projection
            if preprojected:
                self.party.runtime._check(value)
                if self._cache is None or not position or value.shape != (*PREFIX_ROWS, matrix.coefficients.shape[0]):
                    raise SharedMPCError("preprojected QKV requires matching resident prefix rows")
                projected, bound = value, matrix.output_bound(hidden_bound)
            else:
                candidate_qkv = self._candidate_qkv[position // 2] if self._candidate_qkv else None
                projected, bound = await self.plan._project(
                    self.party, value, f"{self.prefix}.{position + 2}",
                    hidden_bound=hidden_bound, constants=candidate_qkv, input_repeats=self._qkv_input_repeats,
                )
                self.projected_rows += PREFIX_ROWS[1]
            return await self._attend_projected(projected, position, hidden_bound, bound)
        except BaseException:
            self.cancel()
            raise
        finally:
            self._busy = False

    def _split_projected(self, projected: SharedTensor, position: int):
        plan, base = self.plan, f"{self.prefix}.{position + 2}"
        query_end = plan.query_heads * plan.width
        key_end = query_end + plan.kv_heads * plan.width

        def split(name, start, stop, heads):
            values = projected.values[..., start:stop].reshape(*PREFIX_ROWS, heads, plan.width)
            return _local_tensor(projected, name, values.transpose(0, 2, 1, 3))

        query = split(f"{base}.query", 0, query_end, plan.query_heads)
        key = split("kv.key", query_end, key_end, plan.kv_heads)
        value = split("kv.value", key_end, projected.shape[-1], plan.kv_heads)
        return query, key, value

    def _stage_precomputed_kv(self, projected: SharedTensor, *, position: int, hidden_bound: int) -> None:
        """Preserve full candidate KV when certified row outputs replace this attention step."""
        self.check_position(position)
        self.party.runtime._check(projected)
        matrix = self.plan.projection
        if (not position or self._cache is None or projected.scale != self.plan.scale
                or projected.shape != (*PREFIX_ROWS, matrix.coefficients.shape[0])):
            raise SharedMPCError("precomputed KV requires matching resident prefix rows")
        _, key, value = self._split_projected(projected, position)
        self._kv_bound = max(self._kv_bound, matrix.output_bound(hidden_bound))
        self._kv_hidden_bound = max(self._kv_hidden_bound, hidden_bound)
        self._pending = key, value

    async def _attend_projected(
        self, projected: SharedTensor, position: int, hidden_bound: int, bound: int,
    ) -> SharedTensor:
        plan, base = self.plan, f"{self.prefix}.{position + 2}"
        query, key, value = self._split_projected(projected, position)

        def expand(tensor, history=None):
            # Each branch reads [common, candidate]; both get fresh attention material.
            rows = tensor.values[0][:, [[0, 1], [0, 2]], :].transpose(1, 0, 2, 3)
            if history is not None:
                rows = np.concatenate((np.broadcast_to(history.values, (2, *history.shape[1:])), rows), axis=2)
            return _local_tensor(tensor, tensor.tensor_id, rows)

        previous_key, previous_value = (
            self._cache.tensors() if self._cache is not None and position else (None, None)
        )
        kv_bound = max(self._kv_bound, bound)
        kv_hidden_bound = max(self._kv_hidden_bound, hidden_bound)
        attention = NetworkSharedAttention(
            self.party, scale=plan.scale, prefix=f"{base}.attention",
            probability_scale=plan.probability_scale, reciprocal_iterations=plan.reciprocal_iterations,
            key_tile_size=plan.key_tile_size, reduced_rounds=plan.reduced_rounds,
            reciprocal_method=plan.reciprocal_method, score_method=plan.score_method,
            score_fusion_encoding=plan.score_encoding_for(position + 2), probability_method=plan.probability_method,
            fused_raw_bound=plan.fused_raw_bound(hidden_bound, kv_hidden_bound) if plan.score_method == "fusion" else None,
            _compact_indexed=self._compact_indexed,
            _public_feedback_scores=self._public_feedback_scores if position else None,
            _prune_certified_qk=self._prune_certified_qk and position > 0,
        )
        if self.reuse_attention:
            layout = PrefixAttentionRows(position + 2)

            def per_query(tensor, history):
                rows = layout.expand_kv(tensor.values, None if history is None else history.values)
                return _local_tensor(tensor, tensor.tensor_id, rows)

            output = await attention.run(
                query, per_query(key, previous_key), per_query(value, previous_value),
                query_bound=bound, key_bound=kv_bound, value_bound=kv_bound, prefix_rows=layout,
            )
        else:
            output = await attention.run(
                expand(query), expand(key, previous_key), expand(value, previous_value),
                query_bound=bound, key_bound=kv_bound, value_bound=kv_bound,
            )
            rows = output.values
            compact = np.stack((rows[0, :, 0], rows[0, :, 1], rows[1, :, 1]), axis=1)[None]
            output = _local_tensor(output, output.tensor_id, compact)
        self._require_active()
        self._kv_bound = kv_bound
        self._kv_hidden_bound = kv_hidden_bound
        self._pending = key, value
        return output
