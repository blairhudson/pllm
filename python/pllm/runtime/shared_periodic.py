"""Certify repeated hidden lanes for an exact sustained decoder graph."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from .shared_mlp import SharedMLPWeights
from .shared_mpc import PublicQuantizedMatrix, SharedMPCError, SharedTensor
from .shared_norm import RMSNormApproximation

if TYPE_CHECKING:
    from .shared_feedback import BinaryFeedbackPlan


def _frozen(words: np.ndarray) -> np.ndarray:
    return np.frombuffer(words.tobytes(), dtype=words.dtype).reshape(words.shape)


def _snapshot_matrix(matrix: PublicQuantizedMatrix) -> PublicQuantizedMatrix:
    owned = replace(matrix, row_multipliers=_frozen(matrix.row_multipliers))
    object.__setattr__(owned, "coefficients", _frozen(owned.coefficients))
    return owned


def _require_repeated(values: np.ndarray, repeats: int, groups: int = 1) -> None:
    if values.shape[-1] % (repeats * groups):
        raise SharedMPCError("periodic decoder lanes do not fit equal groups")
    blocks = values.reshape(*values.shape[:-1], groups, repeats, -1)
    if not np.all(blocks == blocks[..., :1, :]):
        raise SharedMPCError("periodic decoder requires repeated lanes in every public row")


def _require_projection(
    matrix: PublicQuantizedMatrix, repeats: int, *, inputs: int = 1, outputs: int = 1,
) -> None:
    """Fold repeated input lanes symbolically, then prove output rows equal."""
    rows, columns = matrix.coefficients.shape
    if columns % (repeats * inputs) or rows % (repeats * outputs):
        raise SharedMPCError("periodic decoder projection does not fit equal groups")
    folded = matrix.coefficients.reshape(rows, inputs, repeats, -1).sum(axis=2)
    _require_repeated(folded.reshape(rows, -1).T, repeats, outputs)
    _require_repeated(matrix.row_multipliers, repeats, outputs)


def _compact_mlp(
    gate: PublicQuantizedMatrix, up: PublicQuantizedMatrix, down: PublicQuantizedMatrix, repeats: int,
) -> SharedMLPWeights:
    def representative(matrix: PublicQuantizedMatrix) -> tuple[np.ndarray, np.ndarray]:
        rows, columns = matrix.coefficients.shape
        width = rows // repeats
        coefficients = matrix.coefficients[:width].reshape(width, repeats, columns // repeats).sum(axis=1)
        return coefficients, matrix.row_multipliers[:width]

    (g, gm), (u, um), (d, dm) = map(representative, (gate, up, down))
    return SharedMLPWeights(
        g, u, d, gate_row_multipliers=gm, up_row_multipliers=um, down_row_multipliers=dm,
        gate_scale=gate.scale, up_scale=up.scale, down_scale=down.scale,
    )


def _freeze_mlp(mlp: SharedMLPWeights) -> SharedMLPWeights:
    gate, up, down = map(_snapshot_matrix, (mlp.gate_matrix, mlp.up_matrix, mlp.down_matrix))
    owned = replace(
        mlp, gate=gate.coefficients, up=up.coefficients, down=down.coefficients,
        gate_row_multipliers=gate.row_multipliers, up_row_multipliers=up.row_multipliers,
        down_row_multipliers=down.row_multipliers,
    )
    for name, matrix in (("gate_matrix", gate), ("up_matrix", up), ("down_matrix", down)):
        object.__setattr__(owned, name, matrix)
    return owned


@dataclass(frozen=True, slots=True)
class _PeriodicLayer:
    repeats: int
    before_attention: RMSNormApproximation
    before_mlp: RMSNormApproximation
    output: PublicQuantizedMatrix
    mlp: SharedMLPWeights

    def select(self, value: SharedTensor) -> SharedTensor:
        words = np.ascontiguousarray(value.values[..., :self.output.coefficients.shape[0]])
        return SharedTensor(value.session_id, value.tensor_id, value.party, words, value.scale)

    def expand(self, value: SharedTensor) -> SharedTensor:
        words = np.concatenate((value.values,) * self.repeats, axis=-1)
        return SharedTensor(value.session_id, value.tensor_id, value.party, words, value.scale)


def _certify_periodic_feedback(
    feedback: BinaryFeedbackPlan, repeats: int,
) -> tuple[BinaryFeedbackPlan, tuple[_PeriodicLayer, ...]]:
    """Snapshot public parameters and prove repeat closure for every decoder layer.

    Within each attention head, all value features share the same token
    probabilities; the head preserves value-lane equality for any scores.
    Resident KV selection also applies one scalar decision to the whole row.
    No assumption on the private tokens or attention probabilities is needed.
    """
    embeddings = _frozen(feedback.embeddings)
    _require_repeated(embeddings, repeats)
    layers, schedules = [], []
    for layer in feedback.layers:
        attention = layer.attention
        qkv = _snapshot_matrix(attention.projection)
        output = _snapshot_matrix(layer.output)
        mlp = _freeze_mlp(layer.mlp)
        gate, up, down = mlp.gate_matrix, mlp.up_matrix, mlp.down_matrix
        _require_projection(qkv, repeats, outputs=attention.query_heads + 2 * attention.kv_heads)
        _require_projection(output, repeats, inputs=attention.query_heads)
        for matrix in (gate, up, down):
            _require_projection(matrix, repeats)
        pre = replace(layer.before_attention, weight=_frozen(layer.before_attention.weight))
        post = replace(layer.before_mlp, weight=_frozen(layer.before_mlp.weight))
        for norm in (pre, post):
            _require_repeated(norm.weight, repeats)
        width = pre.weight.size // repeats
        # Dividing width by a power of two divides its rounded mean's
        # denominator and square sum by the same factor. The rounded
        # coefficient and every signed normalization floor stay identical.
        schedules.append(_PeriodicLayer(
            repeats, replace(pre, weight=pre.weight[:width]), replace(post, weight=post.weight[:width]),
            _snapshot_matrix(replace(output, coefficients=output.coefficients[:width],
                                     row_multipliers=output.row_multipliers[:width])),
            _freeze_mlp(_compact_mlp(gate, up, down, repeats)),
        ))
        layers.append(replace(
            layer, attention=replace(attention, projection=qkv), output=output, mlp=mlp,
            before_attention=pre, before_mlp=post,
        ))
    owned = replace(feedback, layers=tuple(layers), embeddings=embeddings)
    object.__setattr__(owned, "embeddings", embeddings)
    return owned, tuple(schedules)
