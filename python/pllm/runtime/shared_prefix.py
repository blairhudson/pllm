"""Party-local attention layout for one prompt and two public candidates."""

from __future__ import annotations

import numpy as np

from .shared_attention import NetworkSharedAttention, SharedKVAttentionPlan, _local_tensor
from .shared_mpc import SharedMPCError, SharedTensor
from .shared_party import SharedComputeParty
from .shared_session import SessionStatus


PREFIX_ROWS = (1, 3)


class NetworkSharedPrefixAttention:
    """Project three rows once; use the regular two-branch causal attention."""

    def __init__(self, party: SharedComputeParty, plan: SharedKVAttentionPlan, *, prefix: str):
        self.party, self.plan, self.prefix = party, plan, prefix
        self.projected_rows = 0
        self._kv: tuple[SharedTensor, SharedTensor] | None = None

    def _require_active(self) -> None:
        if self.party.peer.state.status is not SessionStatus.ACTIVE:
            self._kv = None
            raise SharedMPCError("shared prefix attention session is inactive")

    def cache_tensors(self) -> tuple[SharedTensor, SharedTensor]:
        self._require_active()
        if self._kv is None:
            raise SharedMPCError("shared prefix attention cache is empty")
        key, value = self._kv
        key_copy = _local_tensor(key, key.tensor_id, key.values.copy())
        return key_copy, _local_tensor(
            value, value.tensor_id, value.values.copy(),
        )

    def cancel(self) -> None:
        self._kv = None
        self.party.peer.state.abort("shared prefix attention cancelled")
        self.party.preprocessing.cancel()

    async def run(self, hidden: SharedTensor, *, hidden_bound: int) -> SharedTensor:
        # The layer owns the in-flight guard and retires this state on failure.
        self._require_active()
        plan, base = self.plan, f"{self.prefix}.2"
        projected, bound = await self.party.quantized_linear(
            hidden, plan.projection, f"{base}.qkv", signed_bound=hidden_bound,
        )
        self.projected_rows = PREFIX_ROWS[1]
        query_end = plan.query_heads * plan.width
        key_end = query_end + plan.kv_heads * plan.width

        def split(name, start, stop, heads):
            values = projected.values[..., start:stop].reshape(*PREFIX_ROWS, heads, plan.width)
            return _local_tensor(projected, name, values.transpose(0, 2, 1, 3))

        query = split(f"{base}.query", 0, query_end, plan.query_heads)
        key = split("kv.key", query_end, key_end, plan.kv_heads)
        value = split("kv.value", key_end, projected.shape[-1], plan.kv_heads)

        def expand(tensor):
            # [head, branch, token, width] -> [branch, head, token, width]
            # The existing attention schedule still gives every lane fresh material.
            rows = tensor.values[0][:, [[0, 1], [0, 2]], :]
            return _local_tensor(tensor, tensor.tensor_id, rows.transpose(1, 0, 2, 3))

        attention = NetworkSharedAttention(
            self.party, scale=plan.scale, prefix=f"{base}.attention",
            probability_scale=plan.probability_scale, reciprocal_iterations=plan.reciprocal_iterations,
            key_tile_size=plan.key_tile_size, reduced_rounds=plan.reduced_rounds,
            reciprocal_method=plan.reciprocal_method,
        )
        output = await attention.run(
            expand(query), expand(key), expand(value),
            query_bound=bound, key_bound=bound, value_bound=bound,
        )
        self._require_active()
        self._kv = key, value
        rows = output.values
        compact = np.stack((rows[0, :, 0], rows[0, :, 1], rows[1, :, 1]), axis=1)[None]
        return _local_tensor(output, output.tensor_id, compact)
