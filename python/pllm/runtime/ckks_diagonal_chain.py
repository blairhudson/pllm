"""Fixed encrypted upper-diagonal attention, with only the context decrypted."""

import numpy as np

from .ckks_diagonal_attention import FEATURES, POSITIONS
from .ckks_softmax import THOR_EXP, polynomial, reciprocal

ROWS = 4
SHAPES = ((4, 4), (1, 5))
ROTATIONS = (ROWS, ROWS * POSITIONS, ROWS * POSITIONS * 8)
OUTPUT_DEPTH = 14
ROW_SCALE = 0.875
RECIPROCAL_ITERATIONS = 5
CONTEXT_CKKS_ATOL = 5e-5
# At the fixed 2**40 plaintext scale, the last two masked coefficients can
# encode as zero. On |score / 2| <= 1, their combined omission is below 2.3e-11.
EXP_COEFFICIENTS = THOR_EXP[:14]
_ROW = np.arange(ROWS)
_DIAGONAL = np.arange(POSITIONS)
_KEY = (_DIAGONAL[:, None] + _ROW) % POSITIONS


def _repeat(arithmetic, plane):
    plane = np.broadcast_to(plane, (FEATURES, POSITIONS, ROWS))
    return plane.ravel().tolist() * (arithmetic.encoder.slot_count() // plane.size)


def _sum(a, x, stride, count):
    result, shifted = x, x
    for _ in range(count - 1):
        shifted = a.rotate(shifted, stride)
        result = a.add(result, shifted)
    return result


def evaluate(a, query, key, value, *, ordinal):
    rows, prefix = SHAPES[ordinal]
    active = prefix - rows + _ROW + 1
    mask = (_KEY < active) & (_ROW < rows)
    # Fold the public mask and row scale into the polynomial coefficients
    # before squaring, leaving one rescale level for the output mask.
    scale = np.sqrt(np.where(mask, ROW_SCALE / active, 0.0))
    coefficients = [_repeat(a, coefficient * scale) for coefficient in EXP_COEFFICIENTS]

    product = a.multiply(query, key)
    # Feature wraps are periodic: each feature receives the same diagonal scores.
    scores = _sum(a, _sum(a, product, ROTATIONS[1], 8), ROTATIONS[2], 8)
    root = polynomial(a, scores, coefficients)
    weights = a.multiply(root, root)
    denominator = _sum(a, weights, ROTATIONS[0], POSITIONS)
    inverse = reciprocal(a, denominator, RECIPROCAL_ITERATIONS)
    # Only diagonal-zero slots survive both reductions without crossing a
    # feature boundary. Clear the other lanes before returning the ciphertext.
    weighted = _sum(a, a.multiply(weights, value), ROTATIONS[0], POSITIONS)
    output_mask = (_DIAGONAL[:, None] == 0) & (_ROW < rows)
    return a.multiply_plain(a.multiply(weighted, inverse), _repeat(a, output_mask.astype(float)))


class EncryptedDiagonalAttention:
    def __init__(self, client, provider):
        self.client, self.provider = client, provider
        self.operation_counts = {}

    def context(self, query, key, value, scaling):
        if self.client.next_ordinal >= len(SHAPES):
            raise ValueError("encrypted diagonal attention schedule is complete")
        rows, prefix = SHAPES[self.client.next_ordinal]
        if (query.shape != (rows, FEATURES) or key.shape != (prefix, FEATURES)
                or value.shape != key.shape or not all(np.isfinite(x).all() for x in (query, key, value))):
            raise ValueError("input differs from the fixed encrypted diagonal attention schedule")

        # Subtract a common key from every K vector. This implements a
        # softmax-invariant row shift without computing a plaintext score.
        q = np.pad(query.T * (scaling / 2), ((0, 0), (0, ROWS - rows)))[:, None, :]
        k = np.pad((key - key[0]).T, ((0, 0), (0, POSITIONS - prefix)))[:, _KEY]
        v = np.pad(value.T, ((0, 0), (0, POSITIONS - prefix)))[:, _KEY]
        request = self.client.request(_repeat(self.client, q), unit_bound=False)
        operands = self.client.encrypt_frame(_repeat(self.client, k)) + self.client.encrypt_frame(
            _repeat(self.client, v),
        )
        reply = self.provider.exchange("evaluate", request + operands)
        context = self.client.receive(reply.payload, OUTPUT_DEPTH)
        self.operation_counts = reply.header["operation_counts"]
        return np.asarray(context[:FEATURES * POSITIONS * ROWS]).reshape(FEATURES, POSITIONS, ROWS)[:, 0, :rows].T
