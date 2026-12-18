"""Two-token greedy feedback over a resident stack of shared decoder layers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .shared_layer import NetworkSharedLayer, SharedLayerPlan
from .shared_mpc import SharedMPCError, SharedTensor
from .shared_party import SharedComputeParty
from .shared_prefix import PREFIX_ROWS


def _validate_mode(parallel: bool, shared_prefix: bool) -> None:
    if type(parallel) is not bool or type(shared_prefix) is not bool:
        raise SharedMPCError("binary feedback needs boolean schedule choices")
    if shared_prefix and not parallel:
        raise SharedMPCError("shared prefix requires parallel binary feedback")


@dataclass(frozen=True, slots=True)
class BinaryFeedbackPlan:
    """Logits are two output coordinates. Ties go to token zero."""

    layers: tuple[SharedLayerPlan, ...]
    embeddings: np.ndarray
    logits: tuple[int, int]

    def __post_init__(self):
        if not self.layers:
            raise SharedMPCError("feedback needs at least one layer")
        first = self.layers[0]
        width = first.before_attention.weight.size
        bound = first.input_bound
        for layer in self.layers:
            if (layer.capacity < 2 or layer.input_bound < bound
                    or layer.before_attention.weight.size != width
                    or layer.attention.scale != first.attention.scale):
                raise SharedMPCError("incompatible feedback layer transition")
            bound = layer.output_bound
        if (not isinstance(self.embeddings, np.ndarray)
                or self.embeddings.shape != (2, width) or self.embeddings.dtype != np.int64
                or self.embeddings.min() < -first.input_bound or self.embeddings.max() > first.input_bound
                or len(self.logits) != 2 or self.logits[0] == self.logits[1]
                or any(type(i) is not int or not 0 <= i < width for i in self.logits)
                or 2 * bound >= 1 << 62):
            raise SharedMPCError("invalid binary embedding, logits or comparison bound")
        embeddings = self.embeddings.copy()
        embeddings.flags.writeable = False
        object.__setattr__(self, "embeddings", embeddings)

    @property
    def score_bound(self) -> int:
        return 2 * self.layers[-1].output_bound

    @property
    def selection_width(self) -> int:
        # Second token and both positions of K and V in every layer.
        return 1 + sum(4 * p.attention.width * p.attention.kv_heads for p in self.layers)

    def schedule(self, parallel: bool, *, shared_prefix: bool = False):
        """Schedule serial or parallel feedback.

        ``shared_prefix`` compacts row-local work and requires ``parallel``.
        """
        _validate_mode(parallel, shared_prefix)
        floors, products = [], {}
        batch = 2 if parallel else 1
        for start, stop in ([(0, 2)] if parallel else [(0, 1), (1, 2)]):
            for i, layer in enumerate(self.layers):
                shifts, pairs = layer.schedule(f"layer{i}", start, stop, batch=batch, shared_prefix=shared_prefix)
                floors.extend(shifts)
                products.update(pairs)
            rows = PREFIX_ROWS if shared_prefix else (batch, stop - start)
            floors.append((f"head.{stop}", (*rows, 1), self.score_bound.bit_length()))
        if parallel:
            # Common prompt KV is carried through directly in the compact path.
            kv_words = self.selection_width - 1
            products["commit"] = (1, 1 + (kv_words // 2 if shared_prefix else kv_words))
        return floors, products


@dataclass(frozen=True, slots=True)
class SharedFeedbackResult:
    tokens: SharedTensor
    kv: tuple[SharedTensor, ...]


def _feedback_share(party: SharedComputeParty, name: str, values: np.ndarray, scale: int = 1) -> SharedTensor:
    runtime = party.runtime
    return SharedTensor(runtime.session_id, name, runtime.party, np.ascontiguousarray(values), scale)


async def _feedback_head(
    party: SharedComputeParty, plan: BinaryFeedbackPlan, x: SharedTensor, operation: str,
) -> SharedTensor:
    i, j = plan.logits
    # floor((logit0 - logit1) / 2**bits) is -1 iff token one wins.
    bits = plan.score_bound.bit_length()
    score = _feedback_share(party, "score", x.values[..., i:i+1] - x.values[..., j:j+1], 1 << bits)
    sign = await party.truncate(score, operation, bits=bits, signed_bound=plan.score_bound)
    return party.runtime.mul_public(sign, -1, "token")


def _feedback_embedding(party: SharedComputeParty, plan: BinaryFeedbackPlan, token: SharedTensor) -> SharedTensor:
    runtime = party.runtime
    base, other = plan.embeddings
    delta = runtime.mul_public_tensor(runtime.broadcast_last(token, len(base), "index"), other - base, "delta")
    return runtime.reinterpret_scale(runtime.add_public(delta, base, "embedding"),
                                     plan.layers[0].attention.scale, "feedback")


def _public_candidates(party: SharedComputeParty, plan: BinaryFeedbackPlan) -> np.ndarray:
    if party.runtime.party == 0:
        return plan.embeddings.view(np.uint64)
    return np.zeros_like(plan.embeddings, dtype=np.uint64)


async def _select_feedback(
    party: SharedComputeParty, first: np.ndarray, second: np.ndarray,
    branches: list[np.ndarray], operation: str,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Select the next decision and branch state together with one multiplication."""
    packed = np.concatenate([second, *(rows.reshape(2, -1) for rows in branches)], axis=1)
    choice = np.broadcast_to(first, (1, packed.shape[1]))
    delta = await party.multiply(
        _feedback_share(party, "choice", choice),
        _feedback_share(party, "difference", packed[1:] - packed[:1]), operation,
    )
    selected = packed[:1] + delta.values
    offset = 1
    state = []
    for rows in branches:
        end = offset + rows[0].size
        state.append(selected[:, offset:end].reshape(1, *rows.shape[1:]))
        offset = end
    return selected[:, :1], state


async def run_binary_feedback(
    party: SharedComputeParty, plan: BinaryFeedbackPlan, prompt: SharedTensor, *, parallel: bool,
    shared_prefix: bool = False,
) -> SharedFeedbackResult:
    """Return two private decisions and the selected KV state.

    Set ``parallel=True, shared_prefix=True`` to compute row-local prompt work once.
    """
    runtime = party.runtime
    layers = []

    def share(name, values, scale=1):
        return _feedback_share(party, name, values, scale)

    async def forward(x, position):
        for layer in layers:
            x = await layer.run(x, position=position)
        stop = 2 if shared_prefix else position + x.shape[1]
        return await _feedback_head(party, plan, x, f"head.{stop}")

    try:
        _validate_mode(parallel, shared_prefix)
        runtime._check(prompt)
        if prompt.shape != (1, 1, plan.embeddings.shape[1]):
            raise SharedMPCError("binary feedback needs one prompt row")
        batch = 2 if parallel else 1
        layers = [
            NetworkSharedLayer(party, layer, prefix=f"layer{i}", batch=batch, shared_prefix=shared_prefix)
            for i, layer in enumerate(plan.layers)
        ]
        if parallel:
            # Both public alternatives are always evaluated. The prompt stays shared.
            candidates = _public_candidates(party, plan)
            if shared_prefix:
                rows = np.concatenate((prompt.values, candidates[None]), axis=1)
            else:
                rows = np.stack((np.repeat(prompt.values[:, 0], 2, axis=0), candidates), axis=1)
            decisions = await forward(share("branches", rows, prompt.scale), 0)
            first = decisions.values[0, :1]
            second = decisions.values[0, 1:] if shared_prefix else decisions.values[:, 1]
        else:
            token = await forward(prompt, 0)
            first = token.values[0]
            second = (await forward(_feedback_embedding(party, plan, token), 1)).values[:, 0]
        kv = tuple(t for layer in layers for t in layer.attention.cache_tensors())
        if parallel:
            # One Beaver batch selects the second decision and branch-dependent state words.
            # Pack raw ring words; restore each tensor's fixed-point scale after selection.
            branches = [
                t.values[:, :, 1:].transpose(2, 1, 0, 3) if shared_prefix else t.values
                for t in kv
            ]
            second, selected = await _select_feedback(party, first, second, branches, "commit")
            committed = []
            for t, values in zip(kv, selected, strict=True):
                if shared_prefix:
                    values = np.concatenate((t.values[:, :, :1], values), axis=2)
                committed.append(share(t.tensor_id, values, t.scale))
            kv = tuple(committed)
        return SharedFeedbackResult(share("tokens", np.concatenate((first, second), axis=1)), kv)
    except BaseException:
        for layer in layers:
            layer.attention.cancel()
        if not layers:
            party.peer.state.abort("binary feedback cancelled")
            party.preprocessing.cancel()
        raise
