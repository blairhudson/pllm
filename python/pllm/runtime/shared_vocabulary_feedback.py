"""Party-local serial vocabulary feedback with resident decoder KV state."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, replace

import numpy as np

from .shared_attention_capacity import check_packed_attention_floors
from .shared_boolean_comparison import BooleanCarryTruncation, BooleanComparisonSchedule, BooleanSlot
from .shared_embedding_precompute import _PublicEmbeddingPrecompute
from .shared_indexed import IndexedLookup, IndexedLookupSchedule, compress_indexed_lookup
from .shared_layer import NetworkSharedLayer, SharedLayerPlan
from .shared_mpc import SharedMPCError, SharedTensor
from .shared_output import SharedOutputHeadParty, TokenShare
from .shared_party import SharedComputeParty
from .shared_score_fusion import ScoreFloorFusion, ScoreFusionSchedule
from .shared_session import SessionStatus
from .shared_vocabulary import PrivateVocabularyPlan
from .shared_vocabulary_compare import FastVocabularyInventory, VocabularyComparison
from .shared_vocabulary_split import verify_split_comparison_bound


_LookupSlot = IndexedLookup | ScoreFloorFusion | BooleanSlot
_LookupStages = tuple[tuple[_LookupSlot, ...], ...]


@dataclass(frozen=True, slots=True, eq=False)
class VocabularyFeedbackPlan:
    layers: tuple[SharedLayerPlan, ...]
    vocabulary: PrivateVocabularyPlan
    head_weight: np.ndarray
    decisions: int
    precompute_embeddings: bool = False
    packed_attention_values: bool = field(default=False, kw_only=True)
    packed_indexed_keys: bool = field(default=False, kw_only=True)
    _continued_selection: PrivateVocabularyPlan | None = field(init=False, default=None, repr=False)
    _projection_fingerprint: str | None = field(init=False, default=None, repr=False)
    _public_binding: tuple[str, str, _LookupStages] | None = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.layers, tuple) or not self.layers or any(
            not isinstance(layer, SharedLayerPlan) for layer in self.layers
        ):
            raise SharedMPCError("vocabulary feedback needs at least one shared layer")
        if not isinstance(self.vocabulary, PrivateVocabularyPlan):
            raise SharedMPCError("vocabulary feedback needs a private vocabulary plan")
        if type(self.packed_indexed_keys) is not bool or (
            not self.vocabulary.single_opening
            and (self.packed_indexed_keys or any(
                layer.boolean_short_floors or layer.boolean_norm_weight_floors for layer in self.layers
            ))
        ):
            raise SharedMPCError("packed indexed keys and Boolean floors require single-opening vocabulary delivery")
        if self.vocabulary.projected_embeddings is not None:
            raise SharedMPCError("vocabulary feedback must derive projections from its first layer")
        if type(self.precompute_embeddings) is not bool or (
            self.precompute_embeddings and self.vocabulary.algorithm != "radix_fss"
        ):
            raise SharedMPCError("vocabulary feedback precomputation requires radix FSS selection")
        if type(self.packed_attention_values) is not bool or (self.packed_attention_values and (
            not self.vocabulary.single_opening
            or (self.vocabulary.split_selector_levels and not self.vocabulary.packed_split_two_exchange)
            or any(layer.attention.probability_scale != 1 << 16 for layer in self.layers)
        )):
            raise SharedMPCError("packed attention values require compatible 16-bit wide delivery")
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
        verify_split_comparison_bound(self.vocabulary, self.head_weight, hidden_bound=bound)
        if self.precompute_embeddings and self.decisions > 1:
            table = _PublicEmbeddingPrecompute.compile(embeddings, first)
            selection = replace(self.vocabulary, projected_embeddings=np.asarray(table.qkv, dtype=np.int64))
            object.__setattr__(self, "_continued_selection", selection)
            object.__setattr__(self, "_projection_fingerprint", table.fingerprint)

    def _selector(self, stop: int) -> PrivateVocabularyPlan:
        # A final token still returns its residual embedding share, but nobody
        # consumes a final QKV row since the session has no continuation.
        if stop < self.decisions and self._continued_selection is not None:
            return self._continued_selection
        return self.vocabulary

    def graph(self) -> str:
        """Canonical public execution graph for the peer commitment."""
        layers = tuple(asdict(layer) for layer in self.layers)
        for layer in layers:
            if not layer["boolean_short_floors"]:
                del layer["boolean_short_floors"]
            if not layer.get("boolean_norm_weight_floors"):
                layer.pop("boolean_norm_weight_floors", None)
            if not layer["attention"]["contracted_products"]:
                del layer["attention"]["contracted_products"]
        fields = dict(layers=layers, vocabulary=self.vocabulary.graph_fields(),
                      head_weight=self.head_weight, decisions=self.decisions)
        if self._projection_fingerprint is not None:
            fields["embedding_precompute"] = self._projection_fingerprint
        if self.packed_attention_values:
            fields["packed_attention_values"] = "packed_split_two_exchange"
        if self.packed_indexed_keys:
            fields["packed_indexed_keys"] = True
        return json.dumps(
            ["pllm.private_vocabulary_feedback.v1", fields],
            sort_keys=True, separators=(",", ":"), default=np.ndarray.tolist,
        )

    def graph_fingerprint(self) -> str:
        """Commit the decoder, selector and all typed lookup slots."""
        digest, _ = self._graph_binding()
        return digest

    def _graph_binding(self) -> tuple[str, _LookupStages]:
        # Reuse only public, immutable schedules. Rehash the graph at every
        # admission: callers can retain aliases to public layer arrays.
        base = digest = hashlib.sha256(self.graph().encode()).hexdigest()
        cached = self._public_binding
        if cached is not None and cached[0] == base:
            return cached[1], cached[2]
        lookups = []
        self.schedule(lookups=lookups)
        boolean = tuple(tuple(slot for slot in stage if isinstance(slot, BooleanSlot)) for stage in lookups)
        fusion = tuple(tuple(slot for slot in stage if isinstance(slot, ScoreFloorFusion)) for stage in lookups)
        indexed = tuple(tuple(slot for slot in stage if isinstance(slot, IndexedLookup)) for stage in lookups)
        # Match dealer binding order: Boolean, score, then indexed material.
        if any(boolean):
            digest = BooleanComparisonSchedule(digest, boolean).graph_digest
        if any(fusion):
            digest = ScoreFusionSchedule(digest, fusion).graph_digest
        if any(indexed):
            digest = IndexedLookupSchedule(digest, indexed).graph_digest
        stages = tuple(lookups)
        object.__setattr__(self, "_public_binding", (base, digest, stages))
        return digest, stages

    def schedule(self, *, lookups: list[tuple[_LookupSlot, ...]] | None = None):
        """Return floor and multiplication stages; optionally append typed lookup stages."""
        stages = []
        lookup_stages = []
        for start in range(self.decisions):
            stop = start + 1
            floors, products = [], {}
            layer_lookups: list[_LookupSlot] = []
            for index, layer in enumerate(self.layers):
                shifts, pairs = layer.schedule(
                    f"layer{index}", start, stop,
                    preprojected_qkv=bool(index == 0 and start and self._continued_selection is not None),
                    lookups=layer_lookups,
                )
                floors.extend(shifts)
                products.update(pairs)
            if not self.vocabulary.single_opening and any(isinstance(slot, ScoreFloorFusion) for slot in layer_lookups):
                raise SharedMPCError("serial score fusion requires single-opening vocabulary delivery")
            if self.packed_indexed_keys:
                layer_lookups = [
                    compress_indexed_lookup(slot) if isinstance(slot, IndexedLookup) else slot for slot in layer_lookups
                ]
            selector = self._selector(stop)
            operation = f"vocabulary.{stop}"
            shifts, pairs = selector.schedule(operation)
            floors.extend(shifts)
            products.update(pairs)
            stages.append((floors, products))
            lookup_stages.append((
                *layer_lookups, *selector.winner_move_lookup_slots(operation), *selector.boolean_comparison_slots(operation),
            ))
        if lookups is not None:
            lookups.extend(lookup_stages)
        return stages

    def packed_split_operations(self) -> frozenset[str]:
        """Bind packed selector and optional attention floors to exact operations."""
        selector = frozenset(
            name for stop in range(1, self.decisions + 1)
            for name, _, _ in self.vocabulary._comparison_geometry(f"vocabulary.{stop}")[
                self.vocabulary.boolean_selector_levels:self.vocabulary.split_selector_levels
            ]
        )
        return selector.union(self._packed_attention_floors())

    @property
    def packed_split_two_exchange(self) -> bool:
        return (
            self.vocabulary.packed_split_two_exchange
            and self.vocabulary.boolean_selector_levels < self.vocabulary.split_selector_levels
        ) or bool(self._packed_attention_floors())

    def _packed_attention_floors(self) -> dict[str, tuple[int, ...]]:
        if not self.packed_attention_values:
            return {}
        return {
            f"layer{index}.{stop}.attention.value_truncate": (1, layer.attention.query_heads, 1, layer.attention.width)
            for index, layer in enumerate(self.layers)
            for stop in range(2 if layer.attention.probability_method == "serial_indexed" else 1, self.decisions + 1)
        }

    def comparison_schedule(self) -> list[tuple[VocabularyComparison, ...]]:
        """Supplemental radix FSS slots, grouped by resident decision."""
        return [self._selector(stop).comparison_slots(f"vocabulary.{stop}")
                for stop in range(1, self.decisions + 1)]


class NetworkVocabularyFeedback:
    """Run the admitted steps in order. Only the first step accepts a prompt."""

    def __init__(self, party: SharedComputeParty, plan: VocabularyFeedbackPlan):
        self.party, self.plan = party, plan
        self._layers = ()
        self._position = 0
        self._next: SharedTensor | None = None
        self._next_projection: SharedTensor | None = None
        self._busy = self._retired = False
        peer = party.peer
        try:
            digest, lookup_schedule = plan._graph_binding()
            if digest != peer.state.commitment.graph_fingerprint:
                raise SharedMPCError("vocabulary feedback graph differs from peer commitment")
            if plan.packed_attention_values:
                check_packed_attention_floors(party, plan._packed_attention_floors())
            for stage in lookup_schedule:
                for slot in stage:
                    if isinstance(slot, ScoreFloorFusion):
                        if party.score_fusion is None:
                            raise SharedMPCError("vocabulary feedback lacks admitted score fusion")
                        party.score_fusion.check(slot)
                    elif isinstance(slot, IndexedLookup):
                        party.check_indexed_lookup(slot)
                    elif isinstance(slot, BooleanCarryTruncation):
                        slot.check(party)
            if plan.vocabulary.algorithm == "radix_fss" and not plan.vocabulary.single_opening:
                source = party.preprocessing
                if not isinstance(source, FastVocabularyInventory):
                    raise SharedMPCError("vocabulary feedback lacks admitted radix FSS comparisons")
                source.check_comparisons(party, tuple(slot for stage in plan.comparison_schedule() for slot in stage))
            for stop in range(1, plan.decisions + 1):
                selector = plan._selector(stop)
                operation = f"vocabulary.{stop}"
                selector.check_single_opening(party, operation)
                selector.check_winner_move_material(party, operation)
                selector.check_move_budget(
                    operation, session_id=party.runtime.session_id,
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

    @property
    def projected_rows(self) -> tuple[int, ...]:
        """Count rows projected online by each resident layer."""
        return tuple(layer.attention.projected_rows for layer in self._layers)

    def cancel(self) -> None:
        self._next = None
        self._next_projection = None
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
            for index, layer in enumerate(self._layers):
                if index == 0 and self._next_projection is not None:
                    hidden = await layer._run(hidden, position=position, preprojected_qkv=self._next_projection)
                else:
                    hidden = await layer.run(hidden, position=position)
            row = SharedTensor(hidden.session_id, hidden.tensor_id, hidden.party, hidden.values[:, 0, :], hidden.scale)
            generation = f"vocabulary.{position + 1}"
            logits = self._head.project(row, generation, signed_bound=self.plan.layers[-1].output_bound)
            selection = await self.plan._selector(position + 1).select(self.party, logits, generation)
            self._require_active()
            self._next = selection.embedding
            self._next_projection = selection.projected_embedding
            self._position = position + 1
            return selection.token
        except BaseException:
            self.cancel()
            raise
        finally:
            self._busy = False
