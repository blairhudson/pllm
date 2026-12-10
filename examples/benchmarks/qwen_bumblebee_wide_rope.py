"""Generated raw BFV dot -> identity lift -> role-local ring64 RoPE."""

from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
import json
import math

import numpy as np

from examples.benchmarks import qwen_bumblebee_trained_key as key
from examples.benchmarks.qwen_bumblebee_clear_diagnostic import DOMAIN_SLACK, _fixed_scale, _tables


BITS = 16
INPUT_SCALE = Fraction(1, 64)
RADIX = 255
PROFILES = {"int8": 127, "radix255": 32512}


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
        high = (words + 127) // RADIX
        return ((words - RADIX * high).astype(np.int8), high.astype(np.int8))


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

    wire_kind = "generated.bfv.raw_dot_wide_rope.v1"
    phase, position = key.SCHEDULE[-1]
    lift_scale = Fraction(1)
    shift = 1  # The existing factor contract derives 2; lift is exact identity.

    @property
    def input_scale(self):
        return INPUT_SCALE if self.codebook is None else self.codebook.scale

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
            self.wire_kind, self.request.hex(), self.phase, self.position, key.KEY_SHAPE, key.WIDTH,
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

    def wide_row(self, role, words, client_bias):
        local = words.reshape(key.CHANNELS)
        if role == 0:
            if (type(client_bias) is not np.ndarray or client_bias.dtype != np.dtype("<i8")
                    or client_bias.shape != (key.CHANNELS,)
                    or sha256(client_bias.tobytes()).hexdigest() != self.bias_digest):
                raise ValueError("wide RoPE client bias differs from commitment")
            local = local + client_bias.view("<u8")
        elif role != 1 or client_bias is not None:
            raise ValueError("wide RoPE provider cannot add bias")
        diagonal = np.array(self.diagonal, dtype="<i8").view("<u8")
        cross = np.array(self.cross, dtype="<i8").view("<u8")
        return (local * diagonal + local[list(self.partner)] * cross).reshape(key.KEY_SHAPE)


def admit(plan, session, request, weights, bias, *, public_codebook=None):
    if (any(type(digest) is not bytes or len(digest) != 32 for digest in (plan, session, request))
            or weights.values.shape != (key.CHANNELS, key.WIDTH) or weights.values.dtype != np.int8
            or np.any(weights.values == -128) or weights.scales.shape != (key.CHANNELS,)
            or weights.scales.dtype != np.float32 or not np.all(np.isfinite(weights.scales) & (weights.scales > 0))
            or bias.shape != (key.CHANNELS,) or bias.dtype != np.float32 or not np.all(np.isfinite(bias))):
        raise ValueError("invalid raw dot public geometry")
    scales = tuple(map(float, weights.scales))
    maximum = max(scales)
    mantissa, exponent = math.frexp(maximum)
    common = Fraction(math.ldexp(1.0, exponent - int(mantissa == .5)))
    input_scale = INPUT_SCALE if public_codebook is None else public_codebook.scale
    target = input_scale * common / (1 << BITS)
    if target.numerator != 1 or not 2 <= target.denominator <= 1 << 63:
        raise ValueError("raw dot output needs a supported public dyadic scale")
    dot = tuple(map(int, 127 * np.abs(weights.values.astype(np.int64)).sum(axis=1)))
    if any(2 * bound >= key.MODULUS for bound in dot):
        raise ValueError("raw dot exceeds signed BFV range")
    codes = tuple(round(Fraction(float(b)) / (input_scale * Fraction(s)))
                  for b, s in zip(bias, scales, strict=True))
    if any(abs(code) >= 1 << 63 for code in codes):
        raise ValueError("raw dot bias exceeds signed wide range")
    cosine, sine = _tables(RawDotPlan.position)
    lanes = np.arange(key.CHANNELS).reshape(key.HEADS, key.DIM)
    partner = tuple(map(int, np.roll(lanes, key.DIM // 2, axis=1).ravel()))
    signs = np.tile(np.repeat([-1, 1], key.DIM // 2), key.HEADS)
    unit = (1 << BITS) / float(common)
    diagonal = tuple(round(float(c) * s * unit) for c, s in zip(cosine, scales, strict=True))
    cross = tuple(round(float(s) * int(sign) * scales[j] * unit)
                  for s, sign, j in zip(sine, signs, partner, strict=True))
    multiplier = 1 if public_codebook is None else PROFILES[public_codebook.profile] // 127
    magnitude = [multiplier * d + abs(b) for d, b in zip(dot, codes, strict=True)]
    bounds = tuple(abs(diagonal[i]) * magnitude[i] + abs(cross[i]) * magnitude[j]
                   for i, j in enumerate(partner))
    if any(bound >= 1 << 63 for bound in bounds):
        raise ValueError("raw dot rotation exceeds signed wide range")
    local_bias = np.array(codes, dtype="<i8")
    binding = RawDotPlan(plan, session, request, sha256(weights.values.tobytes()).hexdigest(), scales, target,
                          dot, diagonal, cross, partner, sha256(local_bias.tobytes()).hexdigest(), bounds,
                          public_codebook)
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
