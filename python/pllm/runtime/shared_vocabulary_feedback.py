"""Party-local serial vocabulary feedback with resident decoder KV state."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np

from .shared_layer import NetworkSharedLayer, SharedLayerPlan
from .shared_mpc import SharedMPCError, SharedTensor
from .shared_output import SharedOutputHeadParty, TokenShare
from .shared_party import SharedComputeParty
from .shared_session import SessionStatus
from .shared_vocabulary import PrivateVocabularyPlan
from .shared_vocabulary_compare import FastVocabularyInventory, VocabularyComparison


@dataclass(frozen=True, slots=True, eq=False)
class VocabularyFeedbackPlan:
    layers: tuple[SharedLayerPlan, ...]
    vocabulary: PrivateVocabularyPlan
    head_weight: np.ndarray
    decisions: int

    def __post_init__(self) -> None:
        if not isinstance(self.layers, tuple) or not self.layers or any(
            not isinstance(layer, SharedLayerPlan) for layer in self.layers
        ):
            raise SharedMPCError("vocabulary feedback needs at least one shared layer")
        if not isinstance(self.vocabulary, PrivateVocabularyPlan):
            raise SharedMPCError("vocabulary feedback needs a private vocabulary plan")
        first = self.layers[0]
        if type(self.decisions) is not int or not 1 <= self.decisions <= min(p.capacity for p in self.layers):
            raise SharedMPCError("vocabulary feedback decisions exceed resident capacity")
        width = first.before_attention.weight.size
        embeddings = self.vocabulary.embeddings
        if (embeddings.shape[1] != width or self.vocabulary.embedding_scale != first.attention.scale
                or embeddings.min() < -first.input_bound or embeddings.max() > first.input_bound):
            raise SharedMPCError("vocabulary embeddings violate the first layer input contract")
        bound = first.input_bound
        for layer in self.layers:
            if (layer.input_bound < bound or layer.before_attention.weight.size != width
                    or layer.attention.scale != first.attention.scale):
                raise SharedMPCError("vocabulary feedback layer transition is incompatible")
            bound = layer.output_bound
        weight = self.head_weight
        if (not isinstance(weight, np.ndarray) or weight.dtype != np.int8
                or weight.shape != (self.vocabulary.candidates, width)):
            raise SharedMPCError("vocabulary output head needs one signed int8 row per candidate")
        max_l1 = int(np.max(np.sum(np.abs(weight.astype(np.int64)), axis=1)))
        if max_l1 * bound > self.vocabulary.logit_bound:
            raise SharedMPCError("vocabulary output head exceeds the committed logit bound")
        object.__setattr__(self, "head_weight", np.frombuffer(weight.tobytes(), dtype=np.int8).reshape(weight.shape))

    def graph(self) -> str:
        """Canonical public execution graph for the peer commitment."""
        fields = dict(layers=tuple(asdict(layer) for layer in self.layers), vocabulary=self.vocabulary.graph_fields(),
                      head_weight=self.head_weight, decisions=self.decisions)
        return json.dumps(
            ["pllm.private_vocabulary_feedback.v1", fields],
            sort_keys=True, separators=(",", ":"), default=np.ndarray.tolist,
        )

    def schedule(self):
        stages = []
        for start in range(self.decisions):
            stop = start + 1
            floors, products = [], {}
            for index, layer in enumerate(self.layers):
                shifts, pairs = layer.schedule(f"layer{index}", start, stop)
                floors.extend(shifts)
                products.update(pairs)
            shifts, pairs = self.vocabulary.schedule(f"vocabulary.{stop}")
            floors.extend(shifts)
            products.update(pairs)
            stages.append((floors, products))
        return stages

    def comparison_schedule(self) -> list[tuple[VocabularyComparison, ...]]:
        """Supplemental radix FSS slots, grouped by resident decision."""
        return [self.vocabulary.comparison_slots(f"vocabulary.{stop}") for stop in range(1, self.decisions + 1)]


class NetworkVocabularyFeedback:
    """Run the admitted steps in order. Only the first step accepts a prompt."""

    def __init__(self, party: SharedComputeParty, plan: VocabularyFeedbackPlan):
        self.party, self.plan = party, plan
        self._layers = ()
        self._position = 0
        self._next: SharedTensor | None = None
        self._busy = self._retired = False
        peer = party.peer
        try:
            if hashlib.sha256(plan.graph().encode()).hexdigest() != peer.state.commitment.graph_fingerprint:
                raise SharedMPCError("vocabulary feedback graph differs from peer commitment")
            if plan.vocabulary.algorithm == "radix_fss":
                source = party.preprocessing
                if not isinstance(source, FastVocabularyInventory):
                    raise SharedMPCError("vocabulary feedback lacks admitted radix FSS comparisons")
                source.check_comparisons(party, tuple(slot for stage in plan.comparison_schedule() for slot in stage))
            for stop in range(1, plan.decisions + 1):
                plan.vocabulary.check_move_budget(
                    f"vocabulary.{stop}", session_id=party.runtime.session_id,
                    max_opening_elements=party.max_opening_elements, max_payload_bytes=peer.max_payload_bytes,
                )
            self._head = SharedOutputHeadParty(party.runtime, plan.head_weight)
            self._layers = tuple(
                NetworkSharedLayer(party, layer, prefix=f"layer{index}") for index, layer in enumerate(plan.layers)
            )
        except BaseException:
            self.cancel()
            raise

    @property
    def position(self) -> int:
        return self._position

    def cancel(self) -> None:
        self._next = None
        self._retired = True
        if self._layers:
            for layer in self._layers:
                layer.attention.cancel()
        else:
            self.party.peer.state.abort("vocabulary feedback cancelled")
            self.party.preprocessing.cancel()

    def _require_active(self) -> None:
        if self._retired or self.party.peer.state.status is not SessionStatus.ACTIVE:
            self.cancel()
            raise SharedMPCError("vocabulary feedback session is inactive")

    def _require_step_boundary(self) -> SharedTensor:
        self._require_active()
        if self._busy or self._next is None:
            raise SharedMPCError("vocabulary feedback needs a completed step")
        return self._next

    def cache_tensors(self) -> tuple[SharedTensor, ...]:
        """Copy committed party-local KV shares at a completed step boundary."""
        self._require_step_boundary()
        return tuple(tensor for layer in self._layers for tensor in layer.attention.cache_tensors())

    def feedback_tensor(self) -> SharedTensor:
        """Copy the selected party-local embedding share for local validation."""
        share = self._require_step_boundary()
        return SharedTensor(share.session_id, share.tensor_id, share.party, share.values.copy(), share.scale)

    async def run(self, prompt: SharedTensor | None = None) -> TokenShare:
        """Advance resident KV by one row and return only the token share."""
        if self._busy:
            raise SharedMPCError("vocabulary feedback step is in flight")
        self._busy = True
        try:
            self._require_active()
            position = self.position
            if position >= self.plan.decisions:
                raise SharedMPCError("vocabulary feedback schedule is exhausted")
            if position == 0:
                if (prompt is None or prompt.shape != (1, 1, self.plan.head_weight.shape[1])
                        or prompt.scale != self.plan.vocabulary.embedding_scale):
                    raise SharedMPCError("vocabulary feedback needs one initial prompt share")
                self.party.runtime._check(prompt)
                hidden = prompt
            else:
                if prompt is not None or self._next is None:
                    raise SharedMPCError("continued vocabulary feedback must use the resident embedding")
                hidden = self._next
            for layer in self._layers:
                hidden = await layer.run(hidden, position=position)
            row = SharedTensor(hidden.session_id, hidden.tensor_id, hidden.party, hidden.values[:, 0, :], hidden.scale)
            generation = f"vocabulary.{position + 1}"
            logits = self._head.project(row, generation, signed_bound=self.plan.layers[-1].output_bound)
            selection = await self.plan.vocabulary.select(self.party, logits, generation)
            self._require_active()
            self._next = selection.embedding
            self._position = position + 1
            return selection.token
        except BaseException:
            self.cancel()
            raise
        finally:
            self._busy = False
