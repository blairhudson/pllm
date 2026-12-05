"""Fixed encrypted upper-diagonal attention, with only the context decrypted."""

import math

import numpy as np

from .ckks_diagonal_attention import FEATURES, POSITIONS
from .ckks_softmax import NEXUS_DENOMINATOR, THOR_EXP, polynomial, reciprocal, repeated_square

ROWS = 4
SHAPES = ((4, 4), (1, 5))
ROTATIONS = (ROWS, ROWS * POSITIONS, ROWS * POSITIONS * 8)
OUTPUT_DEPTH = 14
ROW_SCALE = 0.875
RECIPROCAL_ITERATIONS = 5
CONTEXT_CKKS_ATOL = 5e-5
NEXUS_ROW_SCALE = 1.25
# A fourth reciprocal step would exhaust the level reserved for the output mask.
NEXUS_RECIPROCAL_ITERATIONS = 3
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


def _layout(ordinal):
    rows, prefix = SHAPES[ordinal]
    active = prefix - rows + _ROW + 1
    mask = (_KEY < active) & (_ROW < rows)
    return active, mask


def _nexus_base_scale(context, active, mask):
    # Snapping each squared ciphertext back to 2**40 multiplies its decoded
    # value by 2**40 / dropped_prime. Fold the reciprocal geometric product
    # into the base using only public parameters. Skip the initial Q·K level.
    level = context.first_context_data().next_context_data()
    correction = 0.0
    for step in range(1, NEXUS_DENOMINATOR.bit_length()):
        prime = level.parms().coeff_modulus()[-1].value()
        correction += math.log(prime / 2**40) / 2**step
        level = level.next_context_data()
    return np.where(mask, math.exp(correction) * (NEXUS_ROW_SCALE / active) ** (1 / NEXUS_DENOMINATOR), 0)


def evaluate(a, query, key, value, *, ordinal, nexus=False):
    rows, _ = SHAPES[ordinal]
    active, mask = _layout(ordinal)
    product = a.multiply(query, key)
    # Feature wraps are periodic: each feature receives the same diagonal scores.
    scores = _sum(a, _sum(a, product, ROTATIONS[1], 8), ROTATIONS[2], 8)
    del product
    if nexus:
        # Q already carries the public base scale and a zero on masked lanes.
        base = a.add_plain(scores, _repeat(a, _nexus_base_scale(a.context, active, mask)))
        weights = repeated_square(a, base)
        iterations = NEXUS_RECIPROCAL_ITERATIONS
    else:
        # Fold the causal mask and row scale into the half-exponential so
        # that squaring leaves enough depth to mask the final context.
        scale = np.sqrt(np.where(mask, ROW_SCALE / active, 0.0))
        coefficients = [_repeat(a, coefficient * scale) for coefficient in EXP_COEFFICIENTS]
        root = polynomial(a, scores, coefficients)
        weights = a.multiply(root, root)
        iterations = RECIPROCAL_ITERATIONS
    denominator = _sum(a, weights, ROTATIONS[0], POSITIONS)
    inverse = reciprocal(a, denominator, iterations)
    # Only diagonal-zero slots survive both reductions without crossing a
    # feature boundary. Clear the other lanes before returning the ciphertext.
    weighted = _sum(a, a.multiply(weights, value), ROTATIONS[0], POSITIONS)
    output_mask = (_DIAGONAL[:, None] == 0) & (_ROW < rows)
    return a.multiply_plain(a.multiply(weighted, inverse), _repeat(a, output_mask.astype(float)))


class EncryptedDiagonalAttention:
    def __init__(self, client, provider, *, nexus=False, resident_cache=False):
        if nexus and resident_cache:
            raise ValueError("resident diagonal cache requires the polynomial softmax schedule")
        self.client, self.provider = client, provider
        self.nexus = nexus
        self.resident_cache = resident_cache
        self.operation_counts = {}
        self.cache_remaining_levels = None

    def context(self, query, key, value, scaling):
        if self.client.next_ordinal >= len(SHAPES):
            raise ValueError("encrypted diagonal attention schedule is complete")
        ordinal = self.client.next_ordinal
        rows, prefix = SHAPES[ordinal]
        first = prefix - rows if self.resident_cache else 0
        if (query.shape != (rows, FEATURES) or key.shape != (prefix - first, FEATURES)
                or value.shape != key.shape or not all(np.isfinite(x).all() for x in (query, key, value))):
            raise ValueError("input differs from the fixed encrypted diagonal attention schedule")

        # A common first-key shift preserves the score spread. With a
        # resident cache, send raw K and an encrypted broadcast anchor once.
        q = np.pad(query.T * scaling, ((0, 0), (0, ROWS - rows)))[:, None, :]
        packed_keys = key if self.resident_cache else key - key[0]
        if self.nexus:
            # Split the public 1/256 factor across both inputs to avoid
            # encoding Q at a much smaller magnitude before encryption.
            divisor = math.sqrt(NEXUS_DENOMINATOR)
            q = q * (_nexus_base_scale(self.client.context, *_layout(ordinal)) / divisor)
            packed_keys = packed_keys / divisor
        else:
            q = q / 2
            if self.resident_cache:
                # Invalid diagonals contain the anchor after the provider
                # subtracts it from zero padding. Keep those scores at zero
                # rather than evaluating the polynomial outside its domain.
                q = q * _layout(ordinal)[1]
        padding = ((0, 0), (first, POSITIONS - prefix))
        k = np.pad(packed_keys.T, padding)[:, _KEY]
        v = np.pad(value.T, padding)[:, _KEY]
        request = self.client.request(_repeat(self.client, q), unit_bound=False)
        operands = self.client.encrypt_frame(_repeat(self.client, k)) + self.client.encrypt_frame(
            _repeat(self.client, v),
        )
        if self.resident_cache and first == 0:
            operands += self.client.encrypt_frame(_repeat(self.client, key[0, :, None, None]))
        reply = self.provider.exchange("evaluate", request + operands)
        context = self.client.receive(reply.payload, OUTPUT_DEPTH)
        self.operation_counts = reply.header["operation_counts"]
        self.cache_remaining_levels = reply.header.get("cache_remaining_levels")
        # Identical periodic tiles encode the same context. The median
        # suppresses occasional per-slot decoding error spikes.
        tiles = np.asarray(context).reshape(-1, FEATURES, POSITIONS, ROWS)
        return np.median(tiles[:, :, 0, :rows], axis=0).T
