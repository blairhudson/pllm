"""Generated-only RMSNorm-domain screen; never grants execution authority."""

from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
import json
from math import isqrt
from threading import Lock

import numpy as np

from examples.benchmarks import qwen_bumblebee_context_proof as box
from examples.benchmarks import qwen_bumblebee_resident_qk as resident


EPSILON = Fraction("0.000001")
NORMALIZATION = "f32:square,mean-last,add-epsilon,sqrt,divide,multiply-gamma"
FLOOR = 1 << resident.wide.RADIX_FLOOR_BITS


_Q18_RADIUS = Fraction(131009, 131072)
_Q18_FIELDS = (
    ("profile", "generated-layer0-q18-exact-floor-v1"),
    ("width", 896), ("scale", 262144), ("input_abs_word", 262144),
    ("gamma_abs_word", 262144), ("epsilon_word", 1),
    ("mean_coefficient", 299593), ("intercept_word", 392960), ("slope_word", -131072),
    ("signed_floor_shifts", (("square", 18), ("mean", 28), ("inverse", 18),
                             ("normalize", 18), ("weight", 18))),
    ("statistic_upper_word", 262146), ("narrow_quality_min_word", 256901),
    ("radius_per_sqrt_width", (_Q18_RADIUS.numerator, _Q18_RADIUS.denominator)),
    ("quantization", ("radix255", "nearest-even", 1, 1024, 255, 32512, "lo-hi")),
)


def _q18_pin(fields):
    """Generated contract only; canonical bytes must match the proved profile."""
    def encode(value):
        return json.dumps(value, separators=(",", ":"), ensure_ascii=True).encode("ascii")

    encoded = encode(fields)
    if encoded != encode(_Q18_FIELDS):
        raise ValueError("generated Q18 numeric profile or signed-floor shifts differ")
    return sha256(b"pllm.bumblebee.generated-q18-numeric.v1\0" + encoded).hexdigest()


def _q18_domain(raw, gamma, normalized, planes, book):
    if (raw.shape[-1] != 896 or book.scale != Fraction(1, 1024)
            or np.any(np.abs(gamma) != 1)):
        raise ValueError("generated Q18 input width, gamma or radix scale differs")
    for values, limit in ((raw, 1), (normalized, Fraction(392960, 262144))):
        if not np.isfinite(values).all() or np.any(np.abs(values) > float(limit)):
            raise ValueError("generated Q18 input or emission outside word bound")
        words = np.ldexp(values, 18)
        if np.any(words != np.trunc(words)):
            raise ValueError("generated Q18 input or emission is not on word grid")
    radius = raw.shape[-1] * _Q18_RADIUS**2
    for row, (lo, hi) in zip(normalized, planes, strict=True):
        if sum(Fraction(float(value))**2 for value in row) > radius:
            raise ValueError("generated Q18 emission outside certified radius")
        # Multiplication by a power of two is exact on the admitted word grid.
        if not np.array_equal(np.rint(np.ldexp(row, 10)), lo.astype(np.int32) + 255 * hi.astype(np.int32)):
            raise ValueError("generated Q18 ordered planes differ from nearest-even words")
    return radius


def _ceil_sqrt(value):
    root = isqrt(value.numerator // value.denominator)
    return root + (root * root != value)


def _dot(left, right):
    if len(left) > len(right):
        left, right = right, left
    return sum(value * right.get(index, 0) for index, value in left.items())


@dataclass(frozen=True)
class _Head:
    vectors: tuple
    gram: tuple
    magnitudes: tuple
    errors: tuple
    denominator: int


def _head(vectors, errors, denominator, radius_squared):
    gram = tuple(tuple(_dot(left, right) for right in vectors) for left in vectors)
    magnitudes = tuple(Fraction(_ceil_sqrt(radius_squared * row[i]), denominator)
                       for i, row in enumerate(gram))
    return _Head(vectors, gram, magnitudes, errors, denominator)


def _score_bound(query, key, radius_squared, *, same_row):
    # For M = Q^T K, ||M||_F^2 = sum_ij <Q_i,Q_j><K_i,K_j>.
    square = sum(a * b for q, k in zip(query.gram, key.gram, strict=True)
                 for a, b in zip(q, k, strict=True))
    if same_row:
        # y^T M y uses sym(M). Its squared Frobenius norm is
        # (||M||_F^2 + tr(M^2))/2; cross-Grams avoid a width-square matrix.
        cross = tuple(tuple(_dot(q, k) for k in key.vectors) for q in query.vectors)
        trace = sum(value * cross[j][i] for i, row in enumerate(cross)
                    for j, value in enumerate(row))
        square = Fraction(square + trace, 2)
    common = query.denominator * key.denominator
    center = Fraction(_ceil_sqrt(square * radius_squared**2), common)
    residual = sum(q * ek + k * eq + eq * ek for q, k, eq, ek in
                   zip(query.magnitudes, key.magnitudes, query.errors, key.errors, strict=True))
    # Real upper bound on an integer dot; round outward for either sign.
    return -(-(center + residual) // FLOOR**2)


def _heads(row, weights, bias, book, radius_squared):
    box._validate_producer(row, weights, bias)
    ratios = tuple(Fraction(gamma) / book.scale for gamma in book.gamma)
    denominator = max(ratio.denominator for ratio in ratios)
    assert all(denominator % ratio.denominator == 0 for ratio in ratios)
    gains = tuple(int(ratio * denominator) for ratio in ratios)
    width = resident.key.DIM
    for start in range(0, len(bias), width):
        vectors, errors = [], []
        for i in range(start, start + width):
            j, a, b = row.partner[i], row.diagonal[i], row.cross[i]
            coefficients = ((col, a * int(x) + b * int(y))
                            for col, (x, y) in enumerate(zip(weights.values[i], weights.values[j], strict=True))
                            if gains[col] and (x or y))
            active = {col: coefficient for col, coefficient in coefficients if coefficient}
            vectors.append({col: coefficient * gains[col] for col, coefficient in active.items()})
            bias_code = a * int(bias[i]) + b * int(bias[j])
            # Quantization error in code units: ±1/2 per nonzero-gamma lane.
            # Signed mathematical floor uses a remainder in [0, FLOOR-1].
            errors.append(Fraction(sum(map(abs, active.values())), 2)
                          + max(abs(bias_code), abs(bias_code - FLOOR + 1)))
        yield _head(tuple(vectors), tuple(errors), denominator, radius_squared)


def _check_row(row, book, radius_squared):
    """Check the exact domain of the emitted binary32 value, then its limbs."""
    energy = Fraction()
    words = []
    for x, gamma in zip(row, book.gamma, strict=True):
        x = Fraction(float(x))
        if gamma:
            energy += (x / Fraction(gamma))**2
        elif x:
            raise ValueError("nonzero activation at zero gamma")
        words.append(round(x / book.scale))
    if energy > radius_squared:
        raise ValueError("normalized activation outside exact gamma-weighted domain")
    actual = book.encode(row[None])
    for lo, hi, word in zip(*actual, words, strict=True):
        if int(lo) + resident.wide.RADIX * int(hi) != word:
            raise ValueError("radix planes differ from exact nearest-even quantizer")
    return actual


def _same_planes(left, right):
    return all(np.array_equal(a, b) for a, b in zip(left, right, strict=True))


class _GeneratedScreen:
    """One-use proof tied to the exact generated prepared object."""

    def __init__(self, inputs, gamma, sources, *, session, request, epsilon=EPSILON):
        if type(epsilon) is not Fraction or epsilon != EPSILON:
            raise ValueError("generated RMSNorm epsilon differs from producer")
        key, wide = resident.key, resident.wide
        raw = resident._source_array(inputs, (len(key.SCHEDULE), key.WIDTH))
        gamma = resident._source_array(gamma, (key.WIDTH,))
        epsilon_f32 = np.float32(float(epsilon))
        # Reuse the pinned reader's staging arithmetic, with the effective
        # binary32 epsilon explicit. Enforce its output domain exactly below.
        normalized = key._normalize(raw, gamma, epsilon_f32)
        book = wide.codebook("radix255", gamma)
        radius_squared = key.WIDTH * Fraction(wide.DOMAIN_SLACK)**2
        planes = tuple(_check_row(row, book, radius_squared) for row in normalized)
        prepared = resident._prepare(normalized, gamma, sources, session, request, refined_context=True)
        try:
            resident._check_issued(prepared, context=True)
            self._bind(raw, gamma, epsilon, normalized, planes, book, prepared)
        finally:
            # Descriptor-only: nothing from this screen can provision roles.
            resident._revoke(prepared)

    @classmethod
    def _from_emission(cls, raw, gamma, sources, session, request, epsilon, normalized, planes, *,
                       q18_fields=None):
        numeric_pin = None
        if q18_fields is not None:
            if epsilon is not None:
                raise ValueError("generated Q18 refuses binary32 epsilon descriptor")
            numeric_pin = _q18_pin(q18_fields)
        book = resident.wide.codebook("radix255", gamma)
        prepared = resident._describe_radix(
            normalized, gamma, sources, session, request, refined_context=True, emitted_planes=planes,
        )
        bound_rows = prepared.keys[-1]
        if (prepared.query_planes is not planes[-1]
                or any(actual is not expected for (_, actual), expected in zip(bound_rows, planes, strict=True))):
            raise ValueError("generated RMSNorm emitted plane custody differs")
        bound = cls.__new__(cls)
        bound._bind(raw, gamma, epsilon, normalized, planes, book, prepared, numeric_pin=numeric_pin)
        return bound

    def _bind(self, raw, gamma, epsilon, normalized, planes, book, prepared, *, numeric_pin=None):
        key, wide = resident.key, resident.wide
        owner = prepared.composition
        k_weights, k_rows, _, _, _, k_bias, bound_rows = prepared.keys
        q = owner.projection
        if (prepared.verified_pins or k_rows != owner.kv.keys
                or tuple(row for row, _ in bound_rows) != k_rows
                or tuple((row.phase, row.position) for row in k_rows) != key.SCHEDULE
                or (q.phase, q.position) != key.SCHEDULE[-1] or q.position != 4
                or any(row.codebook != book for row in (*k_rows, q))):
            raise ValueError("generated RMSNorm producer geometry differs")
        if (prepared.rows.tobytes() != normalized.tobytes()
                or not _same_planes(prepared.query_planes, planes[-1])
                or not all(_same_planes(actual, expected)
                           for (_, actual), expected in zip(bound_rows, planes, strict=True))):
            raise ValueError("generated RMSNorm producer rows differ")
        for array in (raw, gamma, prepared.rows, prepared.query_weights.values, prepared.query_weights.scales,
                      prepared.query_bias, k_weights.values, k_weights.scales, *k_bias,
                      *prepared.query_planes, *(plane for _, pair in bound_rows for plane in pair)):
            box._require_bytes_backing(array)
        digest = sha256()
        if numeric_pin is None:
            epsilon_f32 = np.float32(float(epsilon))
            digest.update(repr((NORMALIZATION, epsilon, epsilon_f32.tobytes(), book, key.SCHEDULE)).encode())
            radius = key.WIDTH * Fraction(wide.DOMAIN_SLACK)**2
        else:
            radius = _q18_domain(raw, gamma, normalized, planes, book)
            digest.update(bytes.fromhex(numeric_pin))
        for payload in (raw.tobytes(), gamma.tobytes(), prepared.rows.tobytes(), owner.operation()):
            digest.update(payload)
        self._prepared = prepared
        self._provenance = digest.hexdigest()
        self._book = book
        self._radius_squared = radius
        self._used = False
        self._lock = Lock()

    def run(self, prepared):
        with self._lock:
            if prepared is not self._prepared:
                raise ValueError("RMSNorm screen producer differs from issued preparation")
            if self._used:
                raise ValueError("RMSNorm screen already consumed")
            self._used = True
        owner = prepared.composition
        q = owner.projection
        k_weights, k_rows, _, _, _, k_bias, _ = prepared.keys
        radius_squared = self._radius_squared
        book = self._book
        query = tuple(_heads(q, prepared.query_weights, prepared.query_bias, book, radius_squared))
        grouped = resident.QUERY_HEADS // resident.key.HEADS
        bounds = [[] for _ in query]
        independent_final = []
        for index, (row, bias) in enumerate(zip(k_rows, k_bias, strict=True)):
            keys = tuple(_heads(row, k_weights, bias, book, radius_squared))
            for h, q_head in enumerate(query):
                k_head = keys[h // grouped]
                same_row = (index == len(k_rows) - 1)
                bound = _score_bound(q_head, k_head, radius_squared, same_row=same_row)
                if same_row:
                    independent = _score_bound(q_head, k_head, radius_squared, same_row=False)
                    independent_final.append(independent)
                    bound = min(bound, independent)
                bounds[h].append(bound)
            del keys, k_head
        del query, q_head
        paired = box._score_bounds(box.producer_paired_score_intervals(prepared))
        intersection = tuple(tuple(min(a, b) for a, b in zip(row, other, strict=True))
                             for row, other in zip(bounds, paired, strict=True))
        value_bounds = tuple(row.floor_bounds for row in owner.kv.values)
        scale = q.floor_scale * k_rows[0].floor_scale
        report = box.range_oracle(intersection, scale, value_bounds)
        return {**report, "producer_sha256": self._provenance, "rmsnorm_bounds": tuple(map(tuple, bounds)),
                "paired_bounds": paired, "independent_final": tuple(independent_final),
                "intersected_bounds": intersection}
