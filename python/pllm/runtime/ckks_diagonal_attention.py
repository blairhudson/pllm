"""Bounded upper-diagonal CKKS contractions for a single attention head."""

import numpy as np

POSITIONS = 8
FEATURES = 64
HALF = POSITIONS * POSITIONS * FEATURES
SLOTS = 2 * HALF
DEPTH = 3  # The degree needed for both operand halves; each contraction consumes one level.
SCORE_ROTATIONS = (1, 2, 4, 8, 16, 32)
VALUE_ROTATIONS = tuple(step * POSITIONS * FEATURES for step in (1, 2, 4))
ROTATIONS = (*SCORE_ROTATIONS, *VALUE_ROTATIONS, HALF)
QUERIES = 4

_ROW = np.arange(POSITIONS)
# Upper diagonal d enters slot (d * positions + row) * features + feature.
_KEY = (_ROW[:, None] + _ROW) % POSITIONS


def evaluate(arithmetic, packed, *, scores):
    """Multiply the two operand halves and reduce along features or diagonals."""
    result = arithmetic.multiply(packed, arithmetic.rotate(packed, HALF))
    for step in SCORE_ROTATIONS if scores else VALUE_ROTATIONS:
        result = arithmetic.add(result, arithmetic.rotate(result, step))
    return result


def _pad(matrix, columns):
    if matrix.ndim != 2 or matrix.shape[1] != columns or not 1 <= matrix.shape[0] <= POSITIONS:
        raise ValueError("matrix exceeds the bounded CKKS diagonal attention extent")
    return np.pad(matrix, ((0, POSITIONS - matrix.shape[0]), (0, 0)))


class DiagonalAttention:
    def __init__(self, client, provider):
        if client.encoder.slot_count() != SLOTS:
            raise ValueError("CKKS diagonal attention requires exactly two packed operand halves")
        self.client, self.provider = client, provider
        self.operation_counts = {}

    def _evaluate(self, left, right):
        operands = np.concatenate((left.ravel(), right.ravel())).tolist()
        frame = self.client.request(operands, unit_bound=False)
        reply = self.provider.exchange("evaluate", frame)
        result = self.client.receive(reply.payload, 1)
        self.operation_counts = reply.header["operation_counts"]
        return np.asarray(result[:HALF]).reshape(POSITIONS, POSITIONS, FEATURES)

    def scores(self, query, key, scale):
        if self.client.next_ordinal % 2:
            raise ValueError("CKKS diagonal attention expects the value contraction")
        left = np.broadcast_to(_pad(query, FEATURES) * scale, (POSITIONS, POSITIONS, FEATURES))
        right = _pad(key, FEATURES)[_KEY]
        reduced = self._evaluate(left, right)
        diagonal = (_ROW[None, :] - _ROW[:, None]) % POSITIONS
        # A feature sum is valid at each block's first lane.
        return reduced[diagonal, _ROW[:, None], 0]

    def values(self, probabilities, value):
        if not self.client.next_ordinal % 2:
            raise ValueError("CKKS diagonal attention expects the score contraction")
        padded_value = _pad(value, FEATURES)
        if probabilities.ndim != 2 or probabilities.shape[1] != value.shape[0]:
            raise ValueError("probabilities and values must describe the same CKKS attention prefix")
        weights = np.pad(probabilities, ((0, 0), (0, POSITIONS - probabilities.shape[1])))
        diagonals = _pad(weights, POSITIONS)[_ROW, _KEY]
        left = np.broadcast_to(diagonals[..., None], (POSITIONS, POSITIONS, FEATURES))
        # The sum over all diagonals is valid in the first diagonal's block.
        return self._evaluate(left, padded_value[_KEY])[0]
