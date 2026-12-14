"""Fixed encrypted upper-diagonal attention with one terminal client opening."""

import hashlib
import math
import struct
from itertools import repeat

import numpy as np

from .ckks_diagonal_attention import FEATURES, POSITIONS
from .ckks_reference import packed_diagonal_linear, square_chain_base_correction, sum_rotated
from .ckks_softmax import (
    NEXUS_DENOMINATOR,
    THOR_EXP,
    bounded_reciprocal,
    double_to,
    polynomial,
    reciprocal,
    repeated_square,
)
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
MEAN_CENTERED_SCORE_RANGE = (-9, 13)
# Degree-10 Chebyshev interpolation of exp(4*x) over [-9/16, 13/16],
# converted to the power basis. Relative error stays below 2.5e-5.
_QUARTER_EXP = (
    0.9999972770859022, 3.999978260329782, 8.000356451962695,
    10.667593795783619, 10.658928373631866, 8.52397714760734,
    5.750302103568089, 3.2771627067124807, 1.4166558832970073,
    0.739854088286195, 0.557185226603454,
)
# Degree-14 Chebyshev interpolant of exp(4*x) on [-9/16, 13/16].
# Each conjugate pair gives (x - Re(root))² + Im(root)². The balanced
# product needs four ciphertext levels; the final plaintext folds in
# the leading coefficient, causal mask and reciprocal input scaling.
_QUARTER_LEADING = 0.005711083168854472
_QUARTER_FACTORS = (
    (1.1234393316132718, 0.030505517282242423),
    (1.0147266296366733, 0.27303869227857963),
    (0.7943501525779809, 0.7473703104541132),
    (0.4535737401024671, 1.4192453821332884),
    (-0.029244794629554274, 2.2040263741472175),
    (-0.7076155112355433, 2.9145211398863182),
    (-1.7448856913277229, 3.1205599987994113),
)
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


def _layout(rows, prefix):
    active = prefix - rows + _ROW + 1
    mask = (_KEY < active) & (_ROW < rows)
    return active, mask


def _nexus_base_scale(active, mask, correction):
    return np.where(mask, correction * (NEXUS_ROW_SCALE / active) ** (1 / NEXUS_DENOMINATOR), 0)


def seal_nexus_base_correction(context):
    return square_chain_base_correction(context, NEXUS_DENOMINATOR.bit_length() - 1, input_depth=1)


def output_projection_terms(rows, slots, diagonals=(0.5, -0.25)):
    """Public two-diagonal O tile and its fused output mask."""
    mask = (_DIAGONAL[:, None] == 0) & (_ROW < rows)
    tile = np.broadcast_to(mask, (FEATURES, POSITIONS, ROWS))
    copies, remainder = divmod(slots, tile.size)
    if not 1 <= rows <= ROWS or copies < 1 or remainder:
        raise ValueError("output projection differs from the CKKS diagonal layout")
    terms = []
    for step, coefficients in zip((0, ROTATIONS[1]), diagonals, strict=True):
        features = np.broadcast_to(coefficients, (FEATURES,))
        terms.append((step, (tile * features[:, None, None]).ravel().tolist() * copies))
    return tuple(terms)


def dense_projection_diagonals(weights, *, input_width=FEATURES, tile_width=2 * FEATURES, baby_count=8):
    """Prepare BSGS diagonals for repeated input groups and packed output tiles.

    An input group repeats across its entire output tile. A giant step shifts
    the whole tile, so counter-rotate each diagonal across that tile. Optional
    leading dimensions carry independent coefficients for interleaved lanes.
    """
    if (weights.ndim < 2 or tile_width < 1 or input_width < 1 or baby_count < 1
            or weights.shape[-2] % tile_width or weights.shape[-1] % input_width
            or tile_width % input_width or input_width % baby_count or not np.isfinite(weights).all()):
        raise ValueError("dense weights differ from the CKKS diagonal layout")
    lanes = weights.shape[:-2]
    outputs, inputs = weights.shape[-2] // tile_width, weights.shape[-1] // input_width
    groups = weights.reshape(*lanes, outputs, tile_width, inputs, input_width).swapaxes(-3, -2)
    diagonals = np.empty((*lanes, inputs, outputs, input_width, tile_width))
    feature = np.arange(tile_width)
    for step in range(input_width):
        giant = step // baby_count * baby_count
        row = (feature - giant) % tile_width
        column = (row + step) % input_width
        diagonals[..., step, :] = groups[..., row, column].swapaxes(-3, -2)
    return diagonals


def _finish_context(a, context, rows, projected, projection_diagonals):
    if projected:
        terms = output_projection_terms(rows, a.encoder.slot_count(), projection_diagonals)
        return packed_diagonal_linear(a, context, terms)
    mask = (_DIAGONAL[:, None] == 0) & (_ROW < rows)
    return a.multiply_plain(context, _repeat(a, mask.astype(float)))


def _doubling_sum(a, value, stages):
    for steps in stages:
        shifted = value
        for step in steps:
            shifted = a.rotate(shifted, step)
        value = a.add(value, shifted)
    return value


def _diagonal_sum(a, value):
    # Rotations 4 and 16 suffice for the 4→8→16 slot steps.
    return _doubling_sum(a, value, ((ROWS,), (ROWS, ROWS), (4 * ROWS,)))


def _bounded_scale(a, value, coefficient):
    exponent = max(0, math.frexp(coefficient)[1] - 1)
    return a.multiply_plain(double_to(a, value, 1 << exponent), _repeat(a, coefficient / 2**exponent))


def _normalized_square(a, weights, iterations, lower, upper, *, fuse_last=False):
    inverse, factor, error = bounded_reciprocal(
        a, _diagonal_sum(a, weights), iterations, lower, upper, fuse_last=fuse_last,
    )
    # With at most six entries, sum(p²) is between sum(p)²/6 and sum(p)².
    low, high = (1 - error)**2 / 6, (1 + error)**2
    # Scale the squared numerator in parallel with the reciprocal.
    square = _bounded_scale(a, a.multiply(weights, weights), 2 / ((low + high) * factor**2))
    return a.multiply(square, a.multiply(inverse, inverse)), low, high


def _quarter_product(a, x, factors):
    if len(factors) == 1:
        shift, offset = factors[0]
        shifted = a.add_plain(x, shift)
        square = a.multiply(shifted, shifted)
        if offset > 2:
            # Keep each encoded coefficient within the packed wire limit.
            offset /= 2
            square = a.add_plain(square, offset)
        return a.add_plain(square, offset)
    mid = len(factors) // 2
    return a.multiply(_quarter_product(a, x, factors[:mid]), _quarter_product(a, x, factors[mid:]))


def mean_centered_attention_context(a, query, key, value, *, ordinal, shapes, refined=False):
    """Packed causal attention using only encrypted Q/K/V and public shapes.

    Q carries the causal mask and 1/(16*sqrt(head_width)). This profile
    covers up to six visible keys and mean-centered scores in [-9, 13].
    The output occupies diagonal zero; the consumer masks the other lanes.
    """
    rows, prefix = shapes[ordinal]
    if not 1 <= rows <= ROWS or not rows <= prefix <= 6:
        raise ValueError("rows or keys exceed the mean-centered CKKS layout")
    active, mask = _layout(rows, prefix)
    product = a.multiply(query, key)
    # Sum 8×8 features using only rotations present in the refresh map.
    _, feature, group = ROTATIONS
    partial = _doubling_sum(a, product, ((feature,), (2 * feature,), (2 * feature, 2 * feature)))
    scores = _doubling_sum(a, partial, ((group,), (2 * group,), (4 * group,)))
    # Keep the mean out of inactive slots before taking powers. Their
    # centered scores need not satisfy the active interval, and multiplying
    # by zero after taking powers is too late to avoid CKKS noise growth.
    negative_mean = a.multiply_plain(_diagonal_sum(a, scores), _repeat(a, np.where(mask, -1 / active, 0)))
    centered = a.add(scores, negative_mean)
    # Jensen gives mean(exp(s/4)) >= 1; the secant on [-9, 13]
    # bounds it above by 10.613. Include the polynomial error in both.
    lower, upper = 0.999975, 10.613 * 1.000025
    scale = 2 / (lower + upper)
    if refined:
        product = _quarter_product(a, centered, _QUARTER_FACTORS)
        quarter = a.multiply_plain(product, _repeat(a, np.where(mask, scale / active * _QUARTER_LEADING, 0)))
        del product
    else:
        coefficients = [_repeat(a, np.where(mask, c * scale / active, 0)) for c in _QUARTER_EXP]
        quarter = polynomial(a, centered, coefficients)
    half, lower, upper = _normalized_square(a, quarter, 2, lower, upper, fuse_last=refined)
    weights, lower, upper = _normalized_square(a, half, 3, lower, upper, fuse_last=refined)
    inverse, factor, _ = bounded_reciprocal(
        a, _diagonal_sum(a, weights), 5 if refined else 4, lower, upper, fuse_last=refined,
    )
    weighted = _diagonal_sum(a, a.multiply(weights, value))
    return a.multiply(_bounded_scale(a, weighted, 1 / factor), inverse)


def attention_context(a, query, key, value, *, ordinal, nexus=False, base_correction=1.0,
                      shapes=SHAPES, score_shift=None, exponential=EXP_COEFFICIENTS, row_scale=None):
    rows, prefix = shapes[ordinal]
    active, mask = _layout(rows, prefix)
    product = a.multiply(query, key)
    # Feature wraps are periodic: each feature receives the same diagonal scores.
    scores = sum_rotated(a, product, repeat(ROTATIONS[1], 7))
    scores = sum_rotated(a, scores, repeat(ROTATIONS[2], 7))
    del product
    if nexus:
        # Q already carries the public base scale and a zero on masked lanes.
        base = a.add_plain(scores, _repeat(a, _nexus_base_scale(active, mask, base_correction)))
        weights = repeated_square(a, base)
        iterations = NEXUS_RECIPROCAL_ITERATIONS
    else:
        # Fold the causal mask and row scale into the half-exponential so
        # that squaring leaves enough depth to mask the final context.
        if score_shift is not None:
            scores = a.add(scores, score_shift)
        scales = ROW_SCALE / active if row_scale is None else row_scale(active)
        scale = np.sqrt(np.where(mask, scales, 0.0))
        coefficients = [_repeat(a, coefficient * scale) for coefficient in exponential]
        root = polynomial(a, scores, coefficients)
        weights = a.multiply(root, root)
        iterations = RECIPROCAL_ITERATIONS
    denominator = sum_rotated(a, weights, repeat(ROTATIONS[0], POSITIONS - 1))
    inverse = reciprocal(a, denominator, iterations)
    # Only diagonal-zero slots survive both reductions without crossing a
    # feature boundary. Clear the other lanes before returning the ciphertext.
    weighted = a.sum_products(((weights, value),), rotations=repeat(ROTATIONS[0], POSITIONS - 1))
    return a.multiply(weighted, inverse)


def evaluate(a, query, key, value, *, ordinal, nexus=False, projected=False, base_correction=1.0,
             shapes=SHAPES, projection_diagonals=(0.5, -0.25)):
    context = attention_context(a, query, key, value, ordinal=ordinal, nexus=nexus,
                                base_correction=base_correction, shapes=shapes)
    return _finish_context(a, context, shapes[ordinal][0], projected, projection_diagonals)


def pack_score_shift(shifts, slots, *, ordinal, shapes=SHAPES):
    rows, prefix = shapes[ordinal]
    if shifts.shape != (rows,) or not np.isfinite(shifts).all():
        raise ValueError("score shifts differ from the CKKS attention rows")
    padded = np.pad(shifts, (0, ROWS - rows))
    return _pack_plane(padded * _layout(rows, prefix)[1], slots)


def add_residual(arithmetic, projected, load):
    if arithmetic.level(projected) != 0 or projected.scale != arithmetic.scale or projected.size() != 2:
        raise ValueError("CKKS residual requires the scheduled level-zero projection")
    return arithmetic.add_downswitched(projected, load())


def pack_attention_operands(query, key, value, scaling, *, ordinal, slots,
                            nexus=False, resident=False, base_correction=1.0, shapes=SHAPES):
    rows, prefix = shapes[ordinal]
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
        q = q * (_nexus_base_scale(*_layout(rows, prefix), base_correction) / divisor)
        packed_keys = packed_keys / divisor
    else:
        q = q / 2
        if resident:
            # Invalid diagonals contain the anchor after subtraction.
            q = q * _layout(rows, prefix)[1]
    padding = ((0, 0), (first, POSITIONS - prefix))
    k = np.pad(packed_keys.T, padding)[:, _KEY]
    v = np.pad(value.T, padding)[:, _KEY]
    return tuple(_pack_plane(plane, slots) for plane in (q, k, v))


def pack_attention_anchor(key, slots):
    return _pack_plane(key[:, None, None], slots)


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
            nexus=self.nexus, resident=self.resident_cache,
            base_correction=seal_nexus_base_correction(self.client.context) if self.nexus else 1.0,
        )
        residual = None if residual_input is None else _packed_residual(self.client, residual_input, rows)
        try:
            request = self.client.request(q, unit_bound=False)
            operands = [self.client.encrypt_frame(x) for x in (k, v)]
            if self.resident_cache and first == 0:
                operands.append(self.client.encrypt_frame(pack_attention_anchor(key[0], self.client.encoder.slot_count())))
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
