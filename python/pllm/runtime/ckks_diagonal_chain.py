"""Fixed encrypted upper-diagonal attention with one terminal client opening."""

import hashlib
import math
import struct
from itertools import repeat

import numpy as np

from .ckks_diagonal_attention import FEATURES, POSITIONS
from .ckks_reference import packed_diagonal_linear, sum_rotated
from .ckks_softmax import NEXUS_DENOMINATOR, THOR_EXP, polynomial, reciprocal, repeated_square
from .seal_frames import validate_frame

ROWS = 4
SHAPES = ((4, 4), (1, 5))
ROTATIONS = (ROWS, ROWS * POSITIONS, ROWS * POSITIONS * 8)
OUTPUT_DEPTH = 14
INPUT_WIDTH = 2 * FEATURES
# The generated public O tile contributes to the second hidden-width block.
OUTPUT_CHANNEL_OFFSET = FEATURES
# Role/version identifies feature-major periodic tiles with diagonal-zero
# support, right zero-padded rows and zero in every other diagonal.
_RESIDUAL_LAYOUT = struct.Struct("<8sQHH")
RESIDUAL_HEADER_BYTES = _RESIDUAL_LAYOUT.size + 32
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


def _residual_header(session, binding, ordinal, request, ciphertext):
    rows, _ = SHAPES[ordinal]
    layout = _RESIDUAL_LAYOUT.pack(b"PLRESID1", ordinal, rows, OUTPUT_CHANNEL_OFFSET)
    digest = hashlib.sha256(session + binding + layout)
    digest.update(request)
    digest.update(ciphertext)
    return layout + digest.digest()


def with_residual(session, binding, ordinal, request, ciphertext):
    header = _residual_header(session, binding, ordinal, request, ciphertext)
    return b"".join((request, header, ciphertext))


def checked_residual(session, binding, ordinal, request, frame, capacity):
    """Check unkeyed request association and public padding before import.

    The digest detects mismatched frames. Anyone able to rewrite the request
    can recompute it; it does not authenticate the sender or ciphertext origin.
    """
    if len(frame) != RESIDUAL_HEADER_BYTES + capacity:
        raise ValueError("invalid CKKS residual frame length")
    ciphertext = memoryview(frame)[RESIDUAL_HEADER_BYTES:]
    if frame[:RESIDUAL_HEADER_BYTES] != _residual_header(session, binding, ordinal, request, ciphertext):
        raise ValueError("CKKS residual request, phase or layout differs")
    validate_frame(ciphertext, capacity)
    return ciphertext


def residual_cost(parameters):
    """Conservative incremental capacity charge, not a measured RSS bound."""
    input_bytes = parameters["ciphertext_frame_bytes"]
    limb_bytes = 2 * parameters["degree"] * 8
    output_bytes = limb_bytes + 4096
    # TenSEAL 0.3.17 calls SEAL 4.3.3's ciphertext mod_switch_to directly:
    # it copies the full source to destination, then drops limbs in place.
    # The first drop allocates the largest scratch (one fewer limb); shrinking
    # changes the destination's logical size without releasing its capacity.
    switch_scratch_bytes = OUTPUT_DEPTH * limb_bytes
    request_bytes = RESIDUAL_HEADER_BYTES + input_bytes
    return {
        "request_bytes": request_bytes,
        # Overlap of sender packing/framing and receiver chunking/join.
        "serialized_overlap_bytes": 4 * request_bytes,
        # Source, full destination, largest scratch, and level-zero add output.
        "live_ciphertext_capacity_bytes": 2 * input_bytes + switch_scratch_bytes + output_bytes,
    }


def _repeat(arithmetic, plane):
    return _pack_plane(plane, arithmetic.encoder.slot_count())


def _pack_plane(plane, slots):
    plane = np.broadcast_to(plane, (FEATURES, POSITIONS, ROWS))
    return plane.ravel().tolist() * (slots // plane.size)


def pack_diagonal_zero(block, slots):
    """Pack a feature block at diagonal zero and repeat it across CKKS slots."""
    tile_size = FEATURES * POSITIONS * ROWS
    if (block.ndim != 2 or not 1 <= len(block) <= ROWS or block.shape[1] != FEATURES
            or slots < tile_size or slots % tile_size or not np.isfinite(block).all()):
        raise ValueError("input differs from the CKKS diagonal-zero layout")
    plane = np.zeros((FEATURES, POSITIONS, ROWS))
    plane[:, 0, :len(block)] = block.T
    return plane.ravel().tolist() * (slots // tile_size)


def _packed_residual(client, residual_input, rows):
    if residual_input.shape != (rows, INPUT_WIDTH):
        raise ValueError("input differs from the fixed CKKS residual block schedule")
    block = residual_input[:, OUTPUT_CHANNEL_OFFSET:OUTPUT_CHANNEL_OFFSET + FEATURES]
    if not np.isfinite(residual_input[:, :OUTPUT_CHANNEL_OFFSET]).all():
        raise ValueError("input differs from the fixed CKKS residual block schedule")
    return pack_diagonal_zero(block, client.encoder.slot_count())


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


def output_projection_terms(rows, slots):
    """Public two-diagonal O tile and its fused output mask."""
    mask = (_DIAGONAL[:, None] == 0) & (_ROW < rows)
    tile = np.broadcast_to(mask, (FEATURES, POSITIONS, ROWS))
    copies, remainder = divmod(slots, tile.size)
    if not 1 <= rows <= ROWS or copies < 1 or remainder:
        raise ValueError("output projection differs from the CKKS diagonal layout")
    return (
        (0, (tile.ravel() * 0.5).tolist() * copies),
        (ROTATIONS[1], (tile.ravel() * -0.25).tolist() * copies),
    )


def _finish_context(a, context, rows, projected):
    if projected:
        return packed_diagonal_linear(a, context, output_projection_terms(rows, a.encoder.slot_count()))
    mask = (_DIAGONAL[:, None] == 0) & (_ROW < rows)
    return a.multiply_plain(context, _repeat(a, mask.astype(float)))


def evaluate(a, query, key, value, *, ordinal, nexus=False, projected=False):
    rows, _ = SHAPES[ordinal]
    active, mask = _layout(ordinal)
    product = a.multiply(query, key)
    # Feature wraps are periodic: each feature receives the same diagonal scores.
    scores = sum_rotated(a, product, repeat(ROTATIONS[1], 7))
    scores = sum_rotated(a, scores, repeat(ROTATIONS[2], 7))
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
    denominator = sum_rotated(a, weights, repeat(ROTATIONS[0], POSITIONS - 1))
    inverse = reciprocal(a, denominator, iterations)
    # Only diagonal-zero slots survive both reductions without crossing a
    # feature boundary. Clear the other lanes before returning the ciphertext.
    weighted = a.sum_products(((weights, value),), rotations=repeat(ROTATIONS[0], POSITIONS - 1))
    return _finish_context(a, a.multiply(weighted, inverse), rows, projected)


def add_residual(arithmetic, projected, load):
    if arithmetic.level(projected) != 0 or projected.scale != arithmetic.scale or projected.size() != 2:
        raise ValueError("CKKS residual requires the scheduled level-zero projection")
    return arithmetic.add_downswitched(projected, load())


def pack_attention_operands(query, key, value, scaling, *, ordinal, slots,
                            nexus=False, resident=False, context=None):
    rows, prefix = SHAPES[ordinal]
    first = prefix - rows if resident else 0
    if (query.shape != (rows, FEATURES) or key.shape != (prefix - first, FEATURES)
            or value.shape != key.shape or not all(np.isfinite(x).all() for x in (query, key, value))):
        raise ValueError("input differs from the fixed encrypted diagonal attention schedule")

    # With a resident cache, send raw K and subtract an encrypted anchor
    # at the provider. Otherwise, shift keys before encryption.
    q = np.pad(query.T * scaling, ((0, 0), (0, ROWS - rows)))[:, None, :]
    packed_keys = key if resident else key - key[0]
    if nexus:
        divisor = math.sqrt(NEXUS_DENOMINATOR)
        q = q * (_nexus_base_scale(context, *_layout(ordinal)) / divisor)
        packed_keys = packed_keys / divisor
    else:
        q = q / 2
        if resident:
            # Invalid diagonals contain the anchor after subtraction.
            q = q * _layout(ordinal)[1]
    padding = ((0, 0), (first, POSITIONS - prefix))
    k = np.pad(packed_keys.T, padding)[:, _KEY]
    v = np.pad(value.T, padding)[:, _KEY]
    return tuple(_pack_plane(plane, slots) for plane in (q, k, v))


class EncryptedDiagonalAttention:
    def __init__(self, client, provider, *, nexus=False, resident_cache=False):
        if nexus and resident_cache:
            raise ValueError("resident diagonal cache requires the polynomial softmax schedule")
        self.client, self.provider = client, provider
        self.nexus = nexus
        self.resident_cache = resident_cache
        self.operation_counts = {}
        self.cache_remaining_levels = None
        self.output_state = None

    def context(self, query, key, value, scaling, *, residual_input=None):
        if self.client.next_ordinal >= len(SHAPES):
            raise ValueError("encrypted diagonal attention schedule is complete")
        ordinal = self.client.next_ordinal
        rows, prefix = SHAPES[ordinal]
        first = prefix - rows if self.resident_cache else 0
        q, k, v = pack_attention_operands(
            query, key, value, scaling, ordinal=ordinal, slots=self.client.encoder.slot_count(),
            nexus=self.nexus, resident=self.resident_cache, context=self.client.context if self.nexus else None,
        )
        residual = None if residual_input is None else _packed_residual(self.client, residual_input, rows)
        try:
            request = self.client.request(q, unit_bound=False)
            operands = [self.client.encrypt_frame(x) for x in (k, v)]
            if self.resident_cache and first == 0:
                operands.append(self.client.encrypt_frame(_repeat(self.client, key[0, :, None, None])))
            request = b"".join((request, *operands))
            del operands
            if residual is not None:
                operand = self.client.encrypt_frame(residual)
                request = with_residual(self.client.session, self.client.binding, ordinal, request, operand)
                del operand
            reply = self.provider.exchange("evaluate", request)
            context = self.client.receive(reply.payload, OUTPUT_DEPTH)
        except BaseException:
            self.client.retire()
            raise
        self.operation_counts = reply.header["operation_counts"]
        self.cache_remaining_levels = reply.header.get("cache_remaining_levels")
        self.output_state = reply.header.get("output_state")
        # Identical periodic tiles encode the same context. The median
        # suppresses occasional per-slot decoding error spikes.
        tiles = np.asarray(context).reshape(-1, FEATURES, POSITIONS, ROWS)
        return np.median(tiles[:, :, 0, :rows], axis=0).T
