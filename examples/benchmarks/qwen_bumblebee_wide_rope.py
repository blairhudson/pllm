"""Wide-ring K/RoPE contracts and pinned CPU-only precision diagnostic."""

from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
import json
import math
import os

import numpy as np

from examples.benchmarks import qwen_bumblebee_trained_key as key
from examples.benchmarks import qwen_bumblebee_clear_diagnostic as clear
from examples.benchmarks.qwen_bumblebee_clear_diagnostic import DOMAIN_SLACK, _fixed_scale, _tables


BITS = 16
INPUT_SCALE = Fraction(1, 64)
RADIX = 255
PROFILES = {"int8": 127, "radix255": 32512}
CPU_PROFILE = "pllm.bumblebee.layer0-k.clear-wide-codebook.v1"


def _radix_digits(words):
    if np.any(np.abs(words.astype(np.int64)) > PROFILES["radix255"]):
        raise ValueError("word outside balanced radix-255 range")
    high = (words + 127) // RADIX
    return (words - RADIX * high).astype(np.int8), high.astype(np.int8)


RADIX_PRODUCTS = ((0, 0), (0, 1), (1, 0), (1, 1))


@dataclass(frozen=True)
class RadixProductOrder:
    """Commit to the four activation/weight products of one projection."""

    projection: bytes

    def __post_init__(self):
        if type(self.projection) is not bytes or len(self.projection) != 32:
            raise ValueError("invalid radix projection operation")

    def operation(self, activation_digit, weight_digit):
        if (type(activation_digit) is not int or type(weight_digit) is not int
                or (activation_digit, weight_digit) not in RADIX_PRODUCTS):
            raise ValueError("invalid radix product digits")
        return sha256(b"generated.bfv.radix255-product.v1\0" + self.projection
                      + bytes((activation_digit, weight_digit))).digest()


class LocalRadixDot:
    """Accumulate one role's centered ring64 products, before bias/RoPE."""

    def __init__(self, order, session, role, shape):
        self._order = order
        self._session = session
        self._role = role
        self._shape = shape
        self._pending = np.zeros(shape, dtype="<u8")
        self._next = 0

    def cancel(self):
        self._pending = None

    @property
    def next_digits(self):
        return None if self._pending is None else RADIX_PRODUCTS[self._next]

    def consume(self, product):
        if self._pending is None:
            raise ValueError("radix projection accumulator unavailable")
        try:
            a, w = RADIX_PRODUCTS[self._next]
            operation = self._order.operation(a, w).hex()
            if (product.session_id, product.party, product.shape, product.scale, product.tensor_id) != (
                    self._session, self._role, self._shape, 1, operation):
                raise ValueError("radix product identity, order or ring unit differs")
            self._pending += np.uint64(RADIX ** (a + w)) * product.values
            self._next += 1
            if self._next < len(RADIX_PRODUCTS):
                return None
            result = self._pending
            result.flags.writeable = False
            self.cancel()
            return result
        except BaseException:
            self.cancel()
            raise


@dataclass(frozen=True)
class Codebook:
    profile: str
    scale: Fraction
    gamma: tuple[float, ...]

    def encode(self, normalized):
        if normalized.dtype not in (np.dtype("float32"), np.dtype("float64")):
            raise ValueError("activation must be a real floating-point row")
        x = normalized.astype(np.float64)
        gamma = np.array(self.gamma)
        nonzero = gamma != 0
        if (x.shape != (1, key.WIDTH) or not np.all(np.isfinite(x))
                or np.any(x[:, ~nonzero] != 0)
                or np.sum((x[:, nonzero] / gamma[nonzero]) ** 2) > key.WIDTH * DOMAIN_SLACK**2):
            raise ValueError("activation outside public RMSNorm domain")
        q = np.rint(x / float(self.scale))
        if np.any(np.abs(q) > PROFILES[self.profile]):
            raise ValueError("activation outside public codebook")
        words = q.astype(np.int32)[0]
        if self.profile == "int8":
            return (words.astype(np.int8),)
        return _radix_digits(words)


def codebook(profile, gamma):
    if (profile not in PROFILES or gamma.shape != (key.WIDTH,)
            or gamma.dtype not in (np.dtype("float32"), np.dtype("float64"))
            or not np.all(np.isfinite(gamma))):
        raise ValueError("invalid public codebook geometry")
    return Codebook(profile, Fraction(_fixed_scale(gamma, PROFILES[profile])), tuple(map(float, gamma)))


@dataclass(frozen=True)
class RawDotLimb:
    row: "RawDotPlan"
    name: str

    def __getattr__(self, name):
        return getattr(self.row, name)

    def operation(self):
        return sha256(self.row.operation() + self.name.encode("ascii")).digest()

    @property
    def multiplier(self):
        return RADIX if self.name == "high" else 1


@dataclass(frozen=True)
class RawDotPlan:
    plan: bytes
    session: bytes
    request: bytes
    weight_digest: str
    weight_scales: tuple[float, ...]
    target_scale: Fraction
    dot_bounds: tuple[int, ...]
    diagonal: tuple[int, ...]
    cross: tuple[int, ...]
    partner: tuple[int, ...]
    bias_digest: str
    wide_bounds: tuple[int, ...]
    codebook: Codebook | None = None
    phase: str = key.SCHEDULE[-1][0]
    position: int = key.SCHEDULE[-1][1]
    heads: int = key.HEADS
    rotate: bool = True

    @property
    def wire_kind(self):
        return ("generated.bfv.raw_dot_wide_rope.v1" if self.rotate
                else "generated.bfv.raw_dot_wide_value.v1")

    lift_scale = Fraction(1)
    shift = 1  # The existing factor contract derives 2; lift is exact identity.

    @property
    def input_scale(self):
        return INPUT_SCALE if self.codebook is None else self.codebook.scale

    @property
    def shape(self):
        return (1, self.heads, 1, key.DIM)

    def limbs(self):
        if self.codebook is None:
            return (self,)
        names = ("int8",) if self.codebook.profile == "int8" else ("low", "high")
        return tuple(RawDotLimb(self, name) for name in names)

    @property
    def lanes(self):
        return tuple((bound, self.lift_scale) for bound in self.dot_bounds)

    def operation(self):
        data = [
            self.wire_kind, self.request.hex(), self.phase, self.position, self.shape, key.WIDTH,
            key.MODULUS, INPUT_SCALE.denominator, BITS, self.shift, self.weight_digest,
            self.weight_scales, self.target_scale.denominator, self.dot_bounds, self.diagonal, self.cross,
            self.partner, self.bias_digest, self.wide_bounds,
        ]
        if self.codebook is not None:
            data.append([self.plan.hex(), self.session.hex(), self.codebook.profile,
                         self.input_scale.numerator, self.input_scale.denominator,
                         self.codebook.gamma, [limb.name for limb in self.limbs()]])
        return sha256(json.dumps(data, separators=(",", ":")).encode()).digest()

    def validate_weights(self, weights):
        if (sha256(weights.values.tobytes()).hexdigest() != self.weight_digest
                or tuple(map(float, weights.scales)) != self.weight_scales):
            raise ValueError("raw dot weights differ from commitment")

    def validate_scale(self):
        scale = self.target_scale
        if (scale.numerator != 1 or not 2 <= scale.denominator <= 1 << 63
                or scale != self.input_scale * _dyadic_weight_envelope(self.weight_scales) / (1 << BITS)):
            raise ValueError("wide projection identity or scale differs")

    def wide_row(self, role, words, client_bias):
        channels = self.heads * key.DIM
        local = words.reshape(channels)
        if role == 0:
            if (type(client_bias) is not np.ndarray or client_bias.dtype != np.dtype("<i8")
                    or client_bias.shape != (channels,)
                    or sha256(client_bias.tobytes()).hexdigest() != self.bias_digest):
                raise ValueError("wide RoPE client bias differs from commitment")
            local = local + client_bias.view("<u8")
        elif role != 1 or client_bias is not None:
            raise ValueError("wide RoPE provider cannot add bias")
        diagonal = np.array(self.diagonal, dtype="<i8").view("<u8")
        cross = np.array(self.cross, dtype="<i8").view("<u8")
        return (local * diagonal + local[list(self.partner)] * cross).reshape(self.shape)


class PublicWideRefusal(ValueError):
    """Public scale or signed certificate exceeds the supported envelope."""


RADIX_FLOOR_BITS = 25


@dataclass(frozen=True)
class RadixWeights:
    values: np.ndarray
    scales: np.ndarray


def radix_dot_bounds(weight_digits):
    bounds = tuple(tuple(map(int, 127 * np.abs(digit.astype(np.int64)).sum(axis=1)))
                   for digit in weight_digits)
    if any(2 * max(lanes) >= key.MODULUS for lanes in bounds):
        raise PublicWideRefusal("radix limb dot exceeds signed BFV range")
    return bounds


@dataclass(frozen=True)
class RadixProjection:
    """Generated two-by-two projection and its fixed exact-floor contract."""

    row: RawDotPlan
    weight_limb_bounds: tuple

    def __getattr__(self, name):
        return getattr(self.row, name)

    def __post_init__(self):
        if (type(self.row) is not RawDotPlan or self.codebook is None or self.codebook.profile != "radix255"
                or len(self.weight_limb_bounds) != 2
                or any(len(lanes) != self.heads * key.DIM for lanes in self.weight_limb_bounds)
                or len(self.wide_bounds) != self.heads * key.DIM
                or any(type(b) is not int or not 0 <= 2 * b < key.MODULUS
                       for lanes in self.weight_limb_bounds for b in lanes)
                or self.dot_bounds != tuple(map(max, zip(*self.weight_limb_bounds, strict=True)))):
            raise PublicWideRefusal("invalid radix limb bounds")
        self.validate_scale()
        if (self.target_scale.denominator % (1 << RADIX_FLOOR_BITS)
                or any(type(b) is not int or not 0 <= b < 1 << 62 for b in self.wide_bounds)
                or not any(self.wide_bounds)):
            raise PublicWideRefusal("radix floor25 requires a strict signed gap and divisible inverse unit")

    def operation(self):
        data = ("generated.bfv.radix255-floor.v1", self.row.operation().hex(),
                RADIX_FLOOR_BITS, self.weight_limb_bounds)
        return sha256(json.dumps(data, separators=(",", ":")).encode()).digest()

    @property
    def floor_scale(self):
        return self.target_scale.denominator >> RADIX_FLOOR_BITS

    @property
    def floor_bounds(self):
        divisor = 1 << RADIX_FLOOR_BITS
        return tuple((b + divisor - 1) // divisor for b in self.wide_bounds)

    def floor_operation(self):
        return f"{self.operation().hex()}.floor25"

    def product_order(self):
        return RadixProductOrder(self.operation())

    def bfv_weight_planes(self, weights):
        limit = PROFILES["radix255"]
        if (weights.values.shape != (self.heads * key.DIM, key.WIDTH)
                or weights.values.dtype != np.int32 or weights.scales.dtype != np.float32
                or np.any((weights.values < -limit) | (weights.values > limit))):
            raise ValueError("invalid full-word radix weights")
        self.validate_weights(weights)
        digits = _radix_digits(weights.values)
        if radix_dot_bounds(digits) != self.weight_limb_bounds:
            raise ValueError("radix weight planes differ from admitted bounds")
        if any(np.any(~np.any(digit, axis=1)) for digit in digits):
            raise PublicWideRefusal("owned BFV radix packing requires nonzero rows in each weight plane")
        return tuple(_freeze_array(digit) for digit in digits)

    def bfv_products(self):
        return tuple(RadixBfvProduct(self, digits) for digits in RADIX_PRODUCTS)


@dataclass(frozen=True)
class RadixBfvProduct:
    projection: RadixProjection
    digits: tuple

    def __post_init__(self):
        self.operation()

    def operation(self):
        return self.projection.product_order().operation(*self.digits)

    def select_weight(self, planes):
        return planes[self.digits[1]]

    def query_operation(self, join):
        if (type(join) is not bytes or len(join) != 32
                or self.projection.heads * key.DIM != key.WIDTH
                or (self.projection.phase, self.projection.position) != key.SCHEDULE[-1]):
            raise ValueError("invalid radix Q join operation")
        return sha256(b"generated.bfv.radix255-query.v1\0" + join + self.operation()).digest()


def admit_radix(plan, session, request, weights, bias, phase_position, codebook, *, heads, rotate=True):
    channels = heads * key.DIM
    limit = PROFILES["radix255"]
    if (any(type(digest) is not bytes or len(digest) != 32 for digest in (plan, session, request))
            or type(rotate) is not bool or heads not in (key.HEADS, key.WIDTH // key.DIM)
            or (not rotate and heads != key.HEADS)
            or phase_position not in key.SCHEDULE or codebook.profile != "radix255"
            or weights.values.shape != (channels, key.WIDTH) or weights.values.dtype != np.int32
            or np.any((weights.values < -limit) | (weights.values > limit))
            or weights.scales.shape != (channels,) or weights.scales.dtype != np.float32
            or not np.all(np.isfinite(weights.scales) & (weights.scales > 0))
            or bias.shape != (channels,) or bias.dtype != np.float32 or not np.all(np.isfinite(bias))):
        raise ValueError("invalid generated radix projection geometry")
    digits = _radix_digits(weights.values)
    limb_bounds = radix_dot_bounds(digits)
    raw_bounds = tuple(map(int, limit * np.abs(weights.values.astype(np.int64)).sum(axis=1)))
    if max(raw_bounds) >= 1 << 63:
        raise PublicWideRefusal("recombined radix dot exceeds signed ring64")
    row, encoded_bias = _plan_rotation(
        plan, session, request, weights, bias, phase_position, codebook, heads,
        tuple(map(max, zip(*limb_bounds, strict=True))), raw_bounds, rotate=rotate,
    )
    return RadixProjection(row, limb_bounds), encoded_bias, tuple(_freeze_array(d) for d in digits)


def validate_radix_activation_planes(planes):
    if (type(planes) is not tuple or len(planes) != 2
            or any(type(plane) is not np.ndarray or plane.shape != (key.WIDTH,)
                   or plane.dtype != np.int8 or plane.flags.writeable or np.any(plane == -128)
                   for plane in planes)):
        raise ValueError("invalid supervised radix activation planes")


def prepare_radix_kv_projection(source, ids, book, rows, *, rotate):
    """Prepare one ordered projection before any dealer inventory is issued."""
    planes = (tuple(map(_freeze_array, book.encode(row[None]))) for row in rows)
    return _prepare_radix_kv_planes(source, ids, book, planes, rotate=rotate)


def _immutable_radix_weights(weights):
    return RadixWeights(_freeze_array(weights.values), _freeze_array(weights.scales))


def _prepare_radix_kv_planes(source, ids, book, activation_planes, *, rotate, immutable=False):
    from examples.benchmarks.qwen_bumblebee_qk_precision import _radix_weights

    matrix, bias = source
    if (matrix.shape != (key.CHANNELS, key.WIDTH) or matrix.dtype != np.float32
            or not np.isfinite(matrix).all()):
        raise ValueError("radix K/V weight must be a finite float32 projection matrix")
    weights = _radix_weights(matrix)
    if immutable:
        weights = _immutable_radix_weights(weights)
    admitted = tuple(admit_radix(*ids, weights, bias, step, book, heads=key.HEADS, rotate=rotate)
                     for step in key.SCHEDULE)
    biases = tuple(_freeze_array(b) if immutable else b for _, b, _ in admitted)
    bound_rows = tuple((binding, planes) for (binding, _, _), planes in
                       zip(admitted, activation_planes, strict=True))
    bindings, products, inputs, steps = key._radix_projection_schedule(weights, bound_rows, rotate=rotate)
    return weights, bindings, products, inputs, steps, biases, bound_rows


def prepare_pinned_radix_kv(*, cache_root, expected_source_digest, session, request):
    """Stage a separately pinned K+V slice and bind both projections to it."""
    source = key._source_digest(expected_source_digest)
    x, gamma, k, v, accounting = key._bounded_checkpoint(
        expected_source_digest=source, include_value=True, cache_root=cache_root,
        whole_file_pins=(key.PUBLISHER_CONFIG_SHA256, key.PUBLISHER_SHARD_SHA256),
    )
    if accounting["verified_source_sha256"] != source:
        raise ValueError("radix K+V source differs from independently attested pin")
    x, gamma, kw, kb, vw, vb = map(_freeze_array, (x, gamma, *k, *v))
    if x.shape != (len(key.SCHEDULE), key.WIDTH) or x.dtype != np.float32:
        raise ValueError("invalid pinned K+V normalized row geometry")
    book = codebook("radix255", gamma)
    plan = sha256(json.dumps([
        "pllm.bumblebee.layer0-kv.protected-radix255-floor25.v1",
        key.linear.MODEL, key.linear.REVISION, key.PUBLISHER_CONFIG_SHA256,
        key.PUBLISHER_SHARD_SHA256, source, key.TOKENS, key.SCHEDULE, "BF16", "float32",
        key.WIDTH, key.HEADS, key.DIM, RADIX, RADIX_FLOOR_BITS,
    ], separators=(",", ":")).encode()).digest()
    ids = plan, session, request
    keys = prepare_radix_kv_projection((kw, kb), ids, book, x, rotate=True)
    values = prepare_radix_kv_projection((vw, vb), ids, book, x, rotate=False)
    key._radix_kv_schedule((keys[0], keys[-1]), (values[0], values[-1]))
    return x, (vw, vb), book, ids, keys, values


def radix_kv_resource_quote(*, source_backing_bytes=0):
    """Quote fixed K/V geometry; source admission must also verify its own pin."""
    base = key.resource_quote()
    lift = supervised_generated_quote()
    source_arrays = 4 * (2 * key.CHANNELS * (key.WIDTH + 1) + (len(key.SCHEDULE) + 1) * key.WIDTH)
    source_work = 2 * source_arrays + key.MIB           # Staged + frozen FP32, bounded hash scratch.
    subtotal = (sum(base["process_peak_bytes_estimate"].values()) - base["source_work_bytes_estimate"]
                + base["launcher_and_report_bytes_estimate"]
                + sum(lift[name] for name in ("row_staging_bytes", "overlapping_pair_provisioning_bytes",
                                              "peer_buffer_allowance_bytes", "terminal_and_kv_bytes"))
                + 2 * 64 * key.CHANNELS * key.WIDTH + 16 * key.MIB)
    if source_backing_bytes:
        subtotal += source_backing_bytes + source_work
    margin = (subtotal + 3) // 4
    return {"source_backing_bytes": source_backing_bytes,
            "source_work_bytes": source_work if source_backing_bytes else 0,
            "subtotal_bytes": subtotal, "margin_bytes": margin, "reserve_bytes": base["host_reserve_bytes"],
            "launch_available_bytes": subtotal + margin + base["host_reserve_bytes"]}


def pinned_radix_kv_resource_quote(expected_source_digest):
    """Pre-open quote requires a supplied selection pin, not a K or QK fallback."""
    key._source_digest(expected_source_digest)
    return radix_kv_resource_quote(source_backing_bytes=key.CHECKPOINT_BYTES)


def admit(plan, session, request, weights, bias, *, public_codebook=None):
    return _plan_row(plan, session, request, weights, bias, key.SCHEDULE[-1], public_codebook)


def admit_query(plan, session, request, weights, bias, *, public_codebook):
    """Generated fixed-INT8 wide query in the full decode head layout."""
    if public_codebook.profile != "int8":
        raise ValueError("wide query requires fixed INT8")
    return _plan_row(plan, session, request, weights, bias, key.SCHEDULE[-1], public_codebook,
                     heads=key.WIDTH // key.DIM)


def _dyadic_weight_envelope(scales):
    mantissa, exponent = math.frexp(max(scales))
    return Fraction(math.ldexp(1.0, exponent - int(mantissa == .5)))


def _plan_row(plan, session, request, weights, bias, phase_position, public_codebook, *, heads=key.HEADS):
    channels = heads * key.DIM
    if (any(type(digest) is not bytes or len(digest) != 32 for digest in (plan, session, request))
            or weights.values.shape != (channels, key.WIDTH) or weights.values.dtype != np.int8
            or np.any(weights.values == -128) or weights.scales.shape != (channels,)
            or weights.scales.dtype != np.float32 or not np.all(np.isfinite(weights.scales) & (weights.scales > 0))
            or bias.shape != (channels,) or bias.dtype != np.float32 or not np.all(np.isfinite(bias))):
        raise ValueError("invalid raw dot public geometry")
    dot = tuple(map(int, 127 * np.abs(weights.values.astype(np.int64)).sum(axis=1)))
    if any(2 * bound >= key.MODULUS for bound in dot):
        raise PublicWideRefusal("raw dot exceeds signed BFV range")
    multiplier = 1 if public_codebook is None else PROFILES[public_codebook.profile] // 127
    return _plan_rotation(plan, session, request, weights, bias, phase_position, public_codebook,
                          heads, dot, [multiplier * bound for bound in dot])


def _plan_rotation(plan, session, request, weights, bias, phase_position, public_codebook,
                   heads, digit_bounds, raw_bounds, *, rotate=True):
    channels = heads * key.DIM
    scales = tuple(map(float, weights.scales))
    common = _dyadic_weight_envelope(scales)
    input_scale = INPUT_SCALE if public_codebook is None else public_codebook.scale
    target = input_scale * common / (1 << BITS)
    if target.numerator != 1 or not 2 <= target.denominator <= 1 << 63:
        raise PublicWideRefusal("raw dot output needs a supported public dyadic scale")
    codes = tuple(round(Fraction(float(b)) / (input_scale * Fraction(s)))
                  for b, s in zip(bias, scales, strict=True))
    if any(abs(code) >= 1 << 63 for code in codes):
        raise PublicWideRefusal("raw dot bias exceeds signed wide range")
    phase, position = phase_position
    unit = (1 << BITS) / float(common)
    if rotate:
        cosine, sine = _tables(position)
        cosine = np.tile(cosine[:key.DIM], heads)
        sine = np.tile(sine[:key.DIM], heads)
        lanes = np.arange(channels).reshape(heads, key.DIM)
        partner = tuple(map(int, np.roll(lanes, key.DIM // 2, axis=1).ravel()))
        signs = np.tile(np.repeat([-1, 1], key.DIM // 2), heads)
        diagonal = tuple(round(float(c) * s * unit) for c, s in zip(cosine, scales, strict=True))
        cross = tuple(round(float(s) * int(sign) * scales[j] * unit)
                      for s, sign, j in zip(sine, signs, partner, strict=True))
    else:
        partner = tuple(range(channels))
        diagonal = tuple(round(s * unit) for s in scales)
        cross = (0,) * channels
    magnitude = [d + abs(b) for d, b in zip(raw_bounds, codes, strict=True)]
    bounds = tuple(abs(diagonal[i]) * magnitude[i] + abs(cross[i]) * magnitude[j]
                   for i, j in enumerate(partner))
    if any(bound >= 1 << 63 for bound in bounds):
        raise PublicWideRefusal("raw dot rotation exceeds signed wide range")
    local_bias = np.array(codes, dtype="<i8")
    binding = RawDotPlan(plan, session, request, sha256(weights.values.tobytes()).hexdigest(), scales, target,
                           digit_bounds, diagonal, cross, partner, sha256(local_bias.tobytes()).hexdigest(), bounds,
                          public_codebook, phase=phase, position=position, heads=heads, rotate=rotate)
    local_bias.flags.writeable = False
    return binding, local_bias


def terminal(binding, client, provider):
    if (client.party != 0 or provider.party != 1 or client.session_id != binding.session.hex()
            or provider.session_id != client.session_id or client.tensor_id != binding.operation().hex()
            or provider.tensor_id != client.tensor_id or any(
                t.shape != key.KEY_SHAPE or t.scale != binding.target_scale.denominator
                or t.values.dtype != np.dtype("<u8") for t in (client, provider)
            )):
        raise ValueError("wide RoPE terminal identity differs")
    signed = (client.values + provider.values).view("<i8")
    if any(abs(int(code)) > bound for code, bound in zip(signed.flat, binding.wide_bounds, strict=True)):
        raise ValueError("wide RoPE terminal exceeds signed certificate")
    return signed


def _scalar_oracle(row, weights, bias, book, position, target):
    # Quantize directly to signed words, without using limbs, array dots, or
    # the planner's bias/rotation coefficients.
    words = [round(Fraction(float(value)) / book.scale) for value in row]
    units = [book.scale * Fraction(float(scale)) for scale in weights.scales]
    projected = [
        sum(a * int(w) for a, w in zip(words, lane, strict=True))
        + round(Fraction(float(b)) / unit)
        for lane, b, unit in zip(weights.values, bias, units, strict=True)
    ]
    half = key.DIM // 2
    result = []
    for i, value in enumerate(projected):
        lane = i % key.DIM
        j = i - lane + (lane + half) % key.DIM
        angle = position / key.linear.QWEN_THETA ** ((lane % half) / half)
        cross = math.sin(angle) * (-1 if lane < half else 1)
        result.append(round(math.cos(angle) * float(units[i] / target)) * value
                      + round(cross * float(units[j] / target)) * projected[j])
    return result


def _binary32_weights(weights):
    weights = weights.astype(np.float32)
    maxima = np.max(np.abs(weights), axis=1)
    scales = np.where(maxima == 0, np.float32(1), maxima / 127)
    if np.any(scales == 0):
        raise ValueError("wide weight scale underflow")
    codes = np.clip(np.rint(weights / scales[:, None]), -127, 127).astype(np.int8)
    codes.flags.writeable = scales.flags.writeable = False
    return key.QuantizedWeight(codes, scales, 8)


def _admitted_rows(x, weights, bias, book, ids):
    rows = []
    for row, phase_position in zip(x, key.SCHEDULE, strict=True):
        binding, client_bias = _plan_row(*ids, weights, bias, phase_position, book)
        digits = book.encode(row[None, :])
        for digit in digits:
            digit.flags.writeable = False
        rows.append((binding, client_bias, digits))
    return tuple(rows)


def prepare_pinned_rows(x, w, bias, gamma, *, source_sha256, session, request, profile):
    """Prepare the five role-local row contracts before any protected setup.

    The caller must obtain source_sha256 from the bounded, independently
    pinned reader. This function does not establish source provenance.
    """
    source = key._source_digest(source_sha256)
    if any(type(digest) is not bytes or len(digest) != 32 or not any(digest)
           for digest in (session, request)) or session == request:
        raise ValueError("wide rows require distinct nonzero session and request identities")
    x, w, bias, gamma = clear._validated_source(x, w, bias, gamma)
    book = codebook(profile, gamma)
    weights = _binary32_weights(w)
    plan = sha256(json.dumps([
        "pllm.bumblebee.layer0-k.pinned-wide.v1", key.linear.REVISION, source, key.SCHEDULE,
        book.profile, book.scale.numerator, book.scale.denominator,
    ], separators=(",", ":")).encode()).digest()
    return weights, _admitted_rows(x, weights, bias.astype(np.float32), book, (plan, session, request))


def supervised_generated_quote():
    """Increment over the existing bounded projection quote; estimates, not RSS."""
    rows, lanes = len(key.SCHEDULE), key.CHANNELS
    # Five digit arrays, encoded bias, and a rounded allowance for Python
    # binding and signed-certificate objects (including Fraction units).
    staging = rows * (key.WIDTH + 8 * lanes) + 2 * key.MIB
    # shared_circuit.rs allocation model at MAX_WIRES, 31 input bits
    # (30-bit plaintext modulus plus carry), 64 output bits. Allow a
    # previous endpoint to finish while its peer starts the next pair.
    provisioning = 2 * (65_536 * 384 + 1024 * (31 + 64) + key.MIB)
    # Four max-sized peer payload buffers plus queue/frame/copy slack.
    peer = 8 * key.MIB
    # Both roles' staged rows, prior/current K/V generations, oracle
    # vectors, one widened weight matrix and Python scalar scratch.
    terminal = 2 * rows * lanes * 8 * 5 + 8 * lanes * key.WIDTH + key.MIB
    subtotal = staging + provisioning + peer + terminal
    base = key.resource_quote()
    margin = (subtotal + 3) // 4
    return {"row_staging_bytes": staging, "overlapping_pair_provisioning_bytes": provisioning,
            "peer_buffer_allowance_bytes": peer, "terminal_and_kv_bytes": terminal,
            "increment_with_margin_bytes": subtotal + margin,
            "launch_available_bytes": base["launch_available_bytes"] + subtotal + margin}


def supervised_generated_policy():
    reserve = key.resource_quote()["host_reserve_bytes"]
    return key._priced_policy(supervised_generated_quote()["launch_available_bytes"] - reserve, reserve)


ATTESTED_SOURCE_SHA256 = "036ad42b96af14e6792fca23eb8aab6eebbb5b1ba976fa423883533050358c92"


def supervised_pinned_quote():
    base = key.resource_quote()
    generated = supervised_generated_quote()
    # Generated floor already charges the full backing file and bounded
    # reader. Add a conservative immutable FP32 snapshot even though part
    # of it overlaps the original staging allowance.
    snapshot = 4 * ((len(key.SCHEDULE) + key.CHANNELS + 1) * key.WIDTH + key.CHANNELS)
    # Both arms are admitted before BFV; keep the second arm's independent
    # contract and quantized weights alive during the first arm.
    second_arm = generated["row_staging_bytes"] + key.WEIGHT_BYTES
    extra = snapshot + second_arm
    return {**generated, "source_backing_already_charged_bytes": base["source_backing_bytes"],
            "immutable_source_bytes": snapshot, "second_arm_preflight_bytes": second_arm,
            "trained_increment_with_margin_bytes": extra + (extra + 3) // 4,
            "launch_available_bytes": generated["launch_available_bytes"] + extra + (extra + 3) // 4}


def _freeze_array(value):
    return np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)


def publish_pinned_packet(output, run_arm):
    """Run fault then success against one authenticated, immutable local snapshot."""
    quote = supervised_pinned_quote()
    reserve = key.resource_quote()["host_reserve_bytes"]
    policy = key._priced_policy(quote["launch_available_bytes"] - reserve, reserve)

    def run(resources):
        x, w, bias, accounting, gamma = key._bounded_checkpoint(
            expected_source_digest=ATTESTED_SOURCE_SHA256,
            expected_config_digest=key.PUBLISHER_CONFIG_SHA256, include_norm=True,
        )
        resources.observe()
        source = accounting["verified_source_sha256"]
        if source != ATTESTED_SOURCE_SHA256:
            raise ValueError("wide packet source differs from attested pin")
        x, w, bias, gamma = map(_freeze_array, (x, w, bias, gamma))
        packet_id = os.urandom(32)
        arms = []
        for arm in ("final-lane-rollback", "exact"):
            request = sha256(json.dumps([
                "pllm.bumblebee.layer0-k.validation.v1", packet_id.hex(), arm, key.linear.MODEL,
                key.linear.REVISION, key.PUBLISHER_CONFIG_SHA256, source, key.TOKENS, key.SCHEDULE, "int8",
            ], separators=(",", ":")).encode()).digest()
            arms.append(prepare_pinned_rows(x, w, bias, gamma, source_sha256=source,
                                            session=os.urandom(32), request=request, profile="int8"))
        resources.observe()
        fault = run_arm(resources, True, (x, w, bias, *arms[0]))
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        resources.observe()
        success = run_arm(resources, False, (x, w, bias, *arms[1]))
        return {**success, "source_kind": "checkpoint", "model": key.linear.MODEL,
                "revision": key.linear.REVISION, "source_sha256": source,
                "publisher_config_sha256": key.PUBLISHER_CONFIG_SHA256,
                "source_staging": accounting, "fault": fault,
                "resource_quote": quote}

    key._controlled_report(output, policy, run)


def _clear_limb_words(plan, weight_words, digits):
    words = np.zeros(len(plan.dot_bounds), dtype="<u8")
    for limb, digit in zip(plan.limbs(), digits, strict=True):
        dot = weight_words @ digit.astype(np.int64)
        if np.any(np.abs(dot) > plan.dot_bounds):
            raise RuntimeError("wide clear limb exceeds signed BFV certificate")
        words += dot.astype("<i8", copy=False).view("<u8") * limb.multiplier
    return words


def _clear_rows(x, weights, bias, book):
    actual = np.empty((len(key.SCHEDULE), key.CHANNELS), dtype=np.float64)
    ids = (bytes(32),) * 3  # CPU arithmetic only; no transport identities.
    weight_words = weights.values.astype(np.int64)
    for i, (plan, encoded_bias, digits) in enumerate(_admitted_rows(x, weights, bias, book, ids)):
        words = _clear_limb_words(plan, weight_words, digits)
        signed = plan.wide_row(0, words, encoded_bias).ravel().view("<i8")
        expected = _scalar_oracle(x[i], weights, bias, book, plan.position, plan.target_scale)
        if (any(abs(v) > limit for v, limit in zip(expected, plan.wide_bounds, strict=True))
                or signed.tolist() != expected):
            raise RuntimeError("wide clear signed integer oracle disagreement")
        actual[i] = signed * float(plan.target_scale)
    return actual


def diagnose(x, w, bias, gamma):
    x, w, real_bias, gamma = clear._validated_source(x, w, bias, gamma)
    # Match the generated path's binary32 weight units without native dispatch.
    weights = _binary32_weights(w)
    _, _, _, reference, rms, baseline = clear._references(x, w, real_bias)
    profiles = {}
    for profile in PROFILES:
        exact_codes = 0
        try:
            book = codebook(profile, gamma)
            actual = _clear_rows(x, weights, bias, book)
            exact_codes = actual.size
            metrics = clear._screen(actual, reference, rms, baseline)
            profiles[profile] = {"status": "pass", **metrics, "exact_codes": exact_codes}
        except PublicWideRefusal:
            profiles[profile] = {"status": "public_certificate"}
        except clear.ProfileRefusal as error:
            profiles[profile] = {"status": str(error), "exact_codes": exact_codes}
    return {"profile": CPU_PROFILE, "shape": [1, key.HEADS, len(key.SCHEDULE), key.DIM],
            "thresholds": clear.SCREENS, "fraction_bits": BITS,
            "nrmse_delta_available": rms != 0, "high_precision_q8": baseline, "profiles": profiles}


def main():
    clear.main(evaluate=diagnose, description="Pinned layer-0 K/RoPE wide-codebook CPU diagnostic.")


if __name__ == "__main__":
    main()
