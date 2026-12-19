"""Exact probability vectors and value floors for single-row attention."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import prod
from typing import TYPE_CHECKING

import numpy as np

from .shared_contraction import MatrixProduct, multiply_matrix
from .shared_indexed import IndexedLookup, IndexedTableRow, IntervalIndexedLookup
from .shared_mpc import SharedMPCError, SharedTensor, _bounded_elements
from .shared_reciprocal import check_signed_gap

if TYPE_CHECKING:
    from .shared_party import SharedComputeParty
    from .shared_score_fusion import ScoreFloorFusion
    from .shared_vocabulary_feedback import VocabularyFeedbackPlan


def key_reduced_vocabulary_plan(
    plan: VocabularyFeedbackPlan, *, packed_values: bool = True, indexed_probability: bool = True,
    boolean_layers: tuple[int, ...] | None = None, boolean_encoding: str | None = None,
    validate: bool = True,
) -> VocabularyFeedbackPlan:
    """Opt in after interval decoder fusion; preserve the public head and original floors.

    ``boolean_layers`` selects zero-based decoder layers that trade continuation
    exchanges for smaller score keys. ``None`` selects all indexed layers.
    ``validate=False`` defers graph admission to an enclosing transform.
    """
    from .shared_attention import _SERIAL_BOOLEAN_ENCODING, _SERIAL_SCORE_ENCODINGS
    from .shared_vocabulary_feedback import VocabularyFeedbackPlan

    if (
        not isinstance(plan, VocabularyFeedbackPlan) or not plan.vocabulary.single_opening
        or type(packed_values) is not bool or type(indexed_probability) is not bool
        or type(validate) is not bool
        or (boolean_encoding is not None and (
            type(boolean_encoding) is not str or boolean_encoding not in _SERIAL_SCORE_ENCODINGS
        ))
        or any(
            layer.attention.score_method != "fusion"
            or layer.attention.reciprocal_method != "indexed_interval"
            or layer.attention.probability_method != "floor"
            or layer.attention.score_fusion_encoding != "interval"
            for layer in plan.layers
        )
    ):
        raise SharedMPCError("attention key reduction requires interval vocabulary decoding")
    if boolean_encoding is None:
        boolean_encoding = _SERIAL_BOOLEAN_ENCODING
    layers = plan.layers
    if boolean_layers is None:
        boolean_layers = tuple(range(len(layers))) if indexed_probability else ()
    if type(boolean_layers) is not tuple or any(
        not indexed_probability or type(index) is not int or not 0 <= index < len(layers) for index in boolean_layers
    ) or len(set(boolean_layers)) != len(boolean_layers):
        raise SharedMPCError("Boolean score selector layers must be distinct indexed attention layers")
    if indexed_probability:
        layers = tuple(replace(
            layer, attention=replace(
                layer.attention, reciprocal_method="indexed", probability_method="serial_indexed",
                score_fusion_encoding=boolean_encoding if index in boolean_layers else "interval",
            ),
        ) for index, layer in enumerate(layers))
    reduced = replace(plan, layers=layers, packed_attention_values=packed_values)
    if validate:
        reduced.graph_fingerprint()
    return reduced


@dataclass(frozen=True, slots=True)
class SerialAttentionProbability:
    """Select the original floored probability from an exact public vector."""

    prefix: str
    score_shape: tuple[int, ...]
    mass_bound: int
    lookup: IntervalIndexedLookup | None
    singleton_deficits: tuple[int, ...] = ()

    @classmethod
    def build(
        cls, prefix: str, fusion: ScoreFloorFusion, reciprocal: IndexedLookup, *, value_bound: int,
    ) -> SerialAttentionProbability:
        batch, heads, queries, count = fusion.shape
        alphabet = fusion.score_alphabet
        if (
            queries != 1 or fusion.reuse_rows or not fusion.selector_outputs
            or reciprocal.shape != (batch, heads, 1, 1) or not 1 <= len(alphabet) <= 32
            or reciprocal.input_scale != fusion.scale
        ):
            raise SharedMPCError("serial probability requires one causal query and an admitted score alphabet")
        row, = reciprocal.rows
        scale, precision = reciprocal.input_scale, reciprocal.output_scale
        if (
            row.origin != count * alphabet[0] or len(row.values) != count * (alphabet[-1] - alphabet[0]) + 1
            or alphabet[0] <= 0 or min(row.values) < 0
        ):
            raise SharedMPCError("serial probability requires a nonnegative reciprocal over the score interval")
        # Sum floor(E_i * inverse / S) <= floor(sum(E_i) * inverse / S).
        mass = max((row.origin + offset) * inverse // scale for offset, inverse in enumerate(row.values))
        check_signed_gap(mass * value_bound)
        if count == 1:
            deficits = tuple(precision - exponential * row.values[exponential - row.origin] // scale
                             for exponential in alphabet)
            if value_bound >= precision or any(deficit not in (0, 1) for deficit in deficits):
                raise SharedMPCError("singleton attention requires a unit probability deficit and bounded values")
            return cls(prefix, fusion.shape, mass, None, deficits)
        _bounded_elements((*fusion.shape, len(alphabet)), 16_384)
        columns = []
        previous = (0,) * len(row.values)
        for exponential in alphabet:
            probability = tuple(exponential * inverse // scale for inverse in row.values)
            columns.append((IndexedTableRow(row.origin, tuple(
                current - prior for current, prior in zip(probability, previous, strict=True)
            )),))
            previous = probability
        lookup = IntervalIndexedLookup(
            f"{prefix}.probability_indexed", reciprocal.shape, scale, precision, columns[0],
            additional_columns=tuple(columns[1:]),
        )
        return cls(prefix, fusion.shape, mass, lookup)

    @property
    def selection_operation(self) -> str:
        return f"{self.prefix}.probability_select"

    @property
    def selection_shape(self) -> tuple[int, ...] | None:
        assert self.lookup is not None
        steps = len(self.lookup.additional_columns)
        return (*self.score_shape, steps) if steps else None

    @property
    def selection_contraction(self) -> MatrixProduct | None:
        shape = self.selection_shape
        if shape is None:
            return None
        batch, heads, queries, keys, steps = shape
        return MatrixProduct((batch, heads), queries * keys, steps, 1)

    async def evaluate(
        self, party: SharedComputeParty, denominator: SharedTensor, selectors: SharedTensor | None, *,
        contracted: bool = False,
    ) -> SharedTensor:
        assert self.lookup is not None
        shape = self.selection_shape
        if shape is not None:
            self._check_selectors(party, selectors, shape)
        vector = await party.lookup_indexed(denominator, self.lookup)
        values = np.broadcast_to(vector.values[..., :1], self.score_shape).copy()
        if shape is not None and contracted:
            spec = self.selection_contraction
            assert spec is not None and selectors is not None
            thresholds = SharedTensor(
                selectors.session_id, selectors.tensor_id, selectors.party,
                selectors.values.reshape(spec.left_shape), 1,
            )
            deltas = SharedTensor(
                vector.session_id, f"{self.prefix}.probability_steps", vector.party,
                np.ascontiguousarray(vector.values[..., 1:].reshape(spec.right_shape)), vector.scale,
            )
            selected = await multiply_matrix(party, thresholds, deltas, self.selection_operation, spec)
            values += selected.values.reshape(self.score_shape)
        elif shape is not None:
            steps = SharedTensor(
                vector.session_id, f"{self.prefix}.probability_steps", vector.party,
                np.ascontiguousarray(np.broadcast_to(vector.values[..., None, 1:], shape)), vector.scale,
            )
            selected = await party.multiply(steps, selectors, self.selection_operation)
            values += selected.values.sum(axis=-1, dtype=np.uint64)
        return SharedTensor(vector.session_id, f"{self.prefix}.probability", vector.party, values, vector.scale)

    def singleton_schedule(
        self, *, kv_heads: int, width: int, value_bound: int,
    ) -> tuple[tuple[str, tuple[int, ...], int], tuple[str, tuple[int, ...], int]]:
        batch, heads, _, _ = self.score_shape
        return (
            (f"{self.prefix}.value_positive", (batch, kv_heads, 1, width), value_bound.bit_length()),
            (f"{self.prefix}.value_correct", (batch, heads, 1, width), 0),
        )

    async def singleton_value(
        self, party: SharedComputeParty, value: SharedTensor, selectors: SharedTensor | None, *,
        value_bound: int,
    ) -> SharedTensor:
        """floor((P-d)*V/P) = V - d*[V>0] for d in {0,1}, |V| < P."""
        runtime = party.runtime
        kv_heads = value.shape[1]
        repeats = self.score_shape[1] // kv_heads
        (sign_name, _, bits), (correct_name, value_shape, _) = self.singleton_schedule(
            kv_heads=kv_heads, width=value.shape[-1], value_bound=value_bound,
        )
        base, *remaining = self.singleton_deficits
        deficit = np.zeros(self.score_shape, dtype=np.uint64)
        if remaining:
            self._check_selectors(party, selectors, (*self.score_shape, len(remaining)))
            deltas = np.array(np.diff(self.singleton_deficits), dtype=np.int64).view(np.uint64)
            deficit = (selectors.values * deltas).sum(axis=-1, dtype=np.uint64)
        if runtime.party == 0:
            deficit += np.uint64(base)
        unique = SharedTensor(
            value.session_id, f"{sign_name}.input", value.party, value.values, 1 << bits,
        )
        below = runtime.add_public(unique, -1, f"{sign_name}.below")
        sign = await party.truncate(below, sign_name, bits=bits, signed_bound=value_bound + 1)
        positive = runtime.add_public(sign, 1, f"{sign_name}.result")
        positive = SharedTensor(
            value.session_id, f"{correct_name}.positive", value.party,
            np.repeat(positive.values, repeats, axis=1), 1,
        )
        defect = SharedTensor(
            value.session_id, f"{correct_name}.deficit", value.party,
            np.ascontiguousarray(np.broadcast_to(deficit, value_shape)), 1,
        )
        correction = await party.multiply(positive, defect, correct_name)
        correction = runtime.reinterpret_scale(correction, value.scale, f"{correct_name}.scaled")
        negative = runtime.mul_public(correction, -1, f"{correct_name}.negative")
        if repeats > 1:
            value = SharedTensor(
                value.session_id, value.tensor_id, value.party, np.repeat(value.values, repeats, axis=1), value.scale,
            )
        return runtime.add(value, negative, f"{self.prefix}.value")

    @staticmethod
    def _check_selectors(party: SharedComputeParty, selectors: SharedTensor | None, shape: tuple[int, ...]) -> None:
        if selectors is None or selectors.shape != shape or selectors.scale != 1:
            raise SharedMPCError("serial probability selectors differ from the admitted score geometry")
        party.runtime._check(selectors)


def check_packed_attention_floors(
    party: SharedComputeParty, floors: dict[str, tuple[int, ...]],
) -> None:
    """Check the committed packed variant before any attention openings."""
    from .shared_wide import (
        DENSE_SPLIT_TWO_EXCHANGE_METHOD, WideComputeParty, WidePreprocessingInventory,
        _TWO_EXCHANGE_SPLIT_METHODS, _split_payload_bytes, dense_split_widths,
    )

    source = party.preprocessing
    if not isinstance(party, WideComputeParty) or not isinstance(source, WidePreprocessingInventory):
        raise SharedMPCError("packed attention floors require wide arithmetic inventory")
    peer = party.peer
    admission = source.wide_admission
    commitment = peer.state.commitment
    if (admission.session_id, admission.graph_digest, admission.schedule_digest) != (
        commitment.session_id, commitment.graph_fingerprint, commitment.schedule_digest,
    ):
        raise SharedMPCError("packed attention floors lack peer-bound admission")
    slots = {slot.operation_id: slot for slot in admission.slots if slot.operation_id in floors}
    for name, shape in floors.items():
        slot = slots.get(name)
        dense = slot is not None and slot.method == DENSE_SPLIT_TWO_EXCHANGE_METHOD
        low_bits = dense_split_widths(16)[0] if dense else 8
        if (slot is None or slot.method not in _TWO_EXCHANGE_SPLIT_METHODS
                or (slot.shape, slot.bits, slot.low_bits) != (shape, 16, low_bits)):
            raise SharedMPCError("packed attention value floor differs from admission")
        source._require_wide(name, shape, 16)
        if prod(shape) > party.max_opening_elements or _split_payload_bytes(
            source.session_id, name, source.party, shape, two_exchange=True, dense_tables=dense,
        ) > peer.max_payload_bytes:
            raise SharedMPCError("packed attention value floor exceeds peer opening limits")
