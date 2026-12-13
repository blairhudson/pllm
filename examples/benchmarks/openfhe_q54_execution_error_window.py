"""Synthetic SSA69/75/94 rescale contributions to point W and its eight-route mean.

Effective units divide the isolated error at SSA94 by S/a31 and weight each
term by |clear102|/max|clear102| for its head. The common SSA101 (64*c101),
later scale gains and max|clear102| factor out of these effective units.
These are two local budget comparisons, not a residual-row bound.

For centered residues divided by their respective dropped primes, a
rescale injects -(r0 + s*r1)/a_out. The two linear injections have a
common minus sign, so each component combines r94 + 2*x75*(a32/q32)*r75
before taking magnitude. The scaled quadratic term is then charged
separately. The mean routes the weighted magnitude upper bounds; it
assumes no cancellation between different roots.

The separate unit-gain profile follows both uses of SSA75. Write A=x75,
B=P(x82)=x102 and K=64*c101. With D the local SSA75 error, H its routed
sum and E the SSA94 error, the perturbed point is
K*((A+D)**2+E)*P(x82+H). SSA69 adds 8*c73*x74 times its local error to D
before either path. All three nonlinear terms are charged before averaging
eight point bounds.

The ideal suffix sends the same eight W errors to SSA110 and to the
V-weighted SSA133. It bounds SSA138 with a shared linear coefficient per
route, the higher terms of the degree-15 reciprocal, and the product cross
term. Compare independent and coupled propagation under the same omissions.
A separate generated arm uses pinned public moduli and scales, then charges
selected gain, encoder, local remainder and suffix errors around the signed
unit reference. The remaining-noise sweep adds conditional SSA54/68 input
radii, the SSA69–101 switch, encoder and drop charges, and a per-physical
switch cap for the first window. These diagnostics do not certify live accuracy.
"""

from collections import Counter
from dataclasses import dataclass, replace
from fractions import Fraction as F
from functools import cache
from hashlib import sha256
from struct import unpack_from
import sys
from time import perf_counter

import numpy as np

from examples.benchmarks import openfhe_q54_execution_error as base
from examples.benchmarks import openfhe_q54_execution_error_parameters as parameters
from examples.benchmarks import openfhe_q54_execution_error_reciprocal as reciprocal
from examples.benchmarks import openfhe_q54_execution_error_residual as residual
from examples.benchmarks import openfhe_q54_execution_error_routed as routed
from examples.benchmarks import openfhe_q54_execution_error_wrap as wrap
from examples.benchmarks import openfhe_q54_lift_bound as directed


U = base.upstream
Q = directed.S
ROUTES = tuple(range(0, 32, 4))
SECRETS = (4096, 1500)  # 1500 is a what-if, never an admitted key cap.
POINT_TARGET, MEAN_TARGET = 410, 200
# Standalone synthetic moduli (reusing test primes, without their order)
# and scales only. SSA75 injects its error after its drop, at a32: the
# incoming product's gain is not applied to that new error. SSA94 squares
# at a32 and injects its own error after its drop, at a31.
Q33, Q32 = reciprocal._TEST_BASIS[29], reciprocal._TEST_BASIS[28]
A32, A31 = Q32 + 3, Q32 - 7
GAIN94 = F(A32**2, Q32 * A31)
SECRET = 4096
GATE = F(1, 1000)
# Synthetic primes, not the ordered context basis. Choose exact rational
# recurrence scales so each modeled drop has gain one. At aligned products
# this assumes exact nominal alignment to the narrower input's scale.
PRIMES = dict(zip(range(28, 37), reciprocal._TEST_BASIS[21:30], strict=True))
SCALES = {36: F(PRIMES[36])}
for towers in range(36, 27, -1):
    SCALES[towers - 1] = SCALES[towers] ** 2 / PRIMES[towers]

WINDOW = (
    (5, 75, 4), (0, 75, 76), (5, 77, 4), (5, 78, 4), (0, 77, 79), (5, 80, 16), (0, 80, 81),
)
RECIPROCAL = (
    (4, 110, 0), (2, 111, 0), (2, 112, 0), (1, 112, 112), (2, 114, 0), (2, 115, 0),
    (1, 113, 116), (1, 115, 115), (2, 118, 0), (2, 119, 0), (1, 117, 120),
    (1, 119, 119), (2, 122, 0), (2, 123, 0), (1, 121, 124),
)
VALUE_WINDOW = tuple((code, left + 51, rhs if code == 5 else rhs + 51) for code, left, rhs in WINDOW)
EARLY_RELIN = ((69, 36), (74, 34), (75, 33), (86, 32), (89, 31), (90, 31), (93, 30), (94, 32))
EARLY_DROP = ((73, 34), (74, 33), (86, 31), (89, 30), (90, 30), (93, 29))
EARLY_ADD = (84, 85, 87, 88, 91, 92)
EARLY_ROUTES = ((76, 0, 4), (78, 0, 2), (79, 0, 2), *((81, j, 1) for j in range(4)))
EARLY_SCALARS = (1.2298891151181575, 1.0, 1.0, -0.35072381037698735, 0.6492761896230126,
                 -0.06150359558267649, 0.3600559748287017, 1.6069620860804377)

OMITTED = (
    "SSA75 via SSA76–93 into SSA102 (and all cross terms with perturbed SSA102)",
    "ciphertext input/encoding, other rescale and key-switch terms, standalone nominal scale drift",
    "SSA101 scalar encoding/rescale, SSA103 alignment/relinearization/rescale, route switch noise",
    "subsequent reciprocal, value, projection, skip and residual-row propagation",
)
COUPLED_OMITTED = (
    "all other rounding, encoding, input, and key-switch errors (including both route windows)",
    "real nominal scale drift and imperfect alignment; this synthetic profile has exact unit gains",
    "native residue correlations; suffix experiment assumes V exact and omits skip error",
    "synthetic a27 is below the shared scale floor D; actual scales and normalization gains remain unverified",
)


@dataclass(frozen=True)
class ClearSuffix:
    x110: bytes
    x125: bytes
    x137: bytes
    v: bytes
    constants: tuple[F, ...]
    c137: F


@dataclass(frozen=True)
class ClearHead:
    phase: base.Phase
    index: int
    x75: bytes
    x102: bytes
    x74: bytes = b""
    x82: bytes = b""
    coefficients: tuple[F, ...] = ()
    suffix: ClearSuffix | None = None
    x69: bytes = b""
    x73: bytes = b""
    score: tuple[bytes, ...] = ()


def _early_rotation_uses(op):
    uses = {75: Counter()}
    for ssa in range(76, 83):
        code, left, rhs = op(ssa)
        if code == 0:
            uses[ssa] = uses[left] + uses[rhs]
        else:
            steps = U.ROTATION_CHAINS.get(rhs, (rhs,))
            base.prior.require(code == 5 and steps == (4,) * (rhs // 4), "wrong early physical rotations")
            uses[ssa] = uses[left] + Counter((ssa, j) for j in range(len(steps)))
    return tuple((ssa, j, count) for (ssa, j), count in sorted(uses[82].items()))


@cache
def _clear_heads():
    from examples.benchmarks import openfhe_q54_execution_error_score as score

    replay = base.generated_replay()
    staged, binding, skip = U._generated_composition_operands()
    candidate = U._checked_generated_candidate(staged, binding, skip)
    captured = []

    def observe(frame, event, result):
        if event != "return" or frame.f_code is not U._program.__code__ or frame.f_locals["prefix"] is None:
            return
        local = frame.f_locals
        reference = replay.heads[len(captured)]
        caller = frame.f_back
        base.prior.require(caller is not None and caller.f_code is U._replay_candidate.__code__
                           and caller.f_locals["head"] == reference.index
                           and caller.f_locals["resident_prefix"] == reference.phase.prefix
                           and local["prefix"] == reference.phase.prefix and local["rows"] == reference.phase.active_rows
                           and sha256(local["data"]).hexdigest() == reference.phase.program
                           and local["execution_order"] == U._DELAYED_VALUE_ORDER
                           and result[0] is local["values"][138], "generated window replay differs")
        levels = local["levels"]
        records = local["records"]

        def op(i):
            return unpack_from("<HHH", records[i - 3])

        graph = (
            (1, 54, 54), *((0, i - 1, i - 1) for i in range(70, 73)), (3, 72, 0), (1, 68, 68),
            (1, 73, 74), *WINDOW,
            (4, 82, 0), (2, 83, 0), (2, 84, 0), (1, 84, 84), (2, 86, 0),
            (2, 87, 0), (1, 85, 88), (1, 87, 87), (2, 90, 0), (2, 91, 0), (1, 89, 92),
            (1, 75, 75), *((0, i - 1, i - 1) for i in range(95, 101)), (3, 100, 0),
            (1, 93, 93), (1, 101, 102), *((code, left + 28, rhs if code == 5 else rhs + 28)
                                          for code, left, rhs in WINDOW),
        )
        cuts = (35,) * 4 + (34, 33) + (32,) * 11 + (31,) * 3 + (30,) * 4 + (29,) + (31,) * 7 + (30, 28) + (27,) * 8
        base.prior.require(tuple(map(op, range(69, 111))) == graph and tuple(levels[69:111]) == cuts
                           and tuple(levels[i] for i in (54, 68)) == (36, 34),
                           "generated coupled window graph or levels differ")
        base.prior.require(_early_rotation_uses(op) == EARLY_ROUTES
                           and all(op(i)[0] == 1 and levels[i] == n - 1 for i, n in EARLY_RELIN)
                           and tuple((i, levels[i]) for i in (73, 74, 86, 89, 90, 93)) == EARLY_DROP,
                           "generated remaining-noise sites differ")
        offsets = {75: (0,), 103: (0,)}
        physical = []
        for ssa in (*range(76, 83), *range(104, 111)):
            opcode, left, rhs = op(ssa)
            if opcode == 5:
                steps = U.ROTATION_CHAINS.get(rhs, (rhs,))
                base.prior.require(sum(steps) == rhs, "generated W physical route offset differs")
                physical.extend(steps)
            offsets[ssa] = offsets[left] + offsets[rhs] if opcode == 0 else tuple(x + rhs for x in offsets[left])
        base.prior.require(offsets[82] == offsets[110] == ROUTES and physical == [4] * 14
                           and len(reciprocal._window_switches(reference)) == 7, "generated W routes differ")
        coefficients = []
        for ssa in (73, 84, 85, 87, 88, 91, 92, 101):
            lanes = np.frombuffer(records[ssa - 3], "<f8", offset=6)
            base.prior.require(len(lanes) == (U.SLOTS if ssa in (73, 101) else 1)
                               and np.all(lanes == lanes[0]), "window scalar differs by lane")
            coefficients.append(F(float(lanes[0])))
        base.prior.require(tuple(coefficients) == tuple(map(F, EARLY_SCALARS)),
                           "generated remaining-noise scalar constants differ")

        def endpoints(ssa):
            return np.asarray(local["values"][ssa], dtype="<f8", order="C").tobytes()

        x74, x75, x82, x102 = map(endpoints, (74, 75, 82, 102))
        base.prior.require(sha256(x102).hexdigest() == reference.input_cuts[2].digest,
                           "generated SSA102 clear endpoint digest differs")
        suffix_graph = (*RECIPROCAL, (1, 103, 2), *VALUE_WINDOW,
                        *((0, i - 1, i - 1) for i in range(134, 137)), (3, 136, 0), (1, 137, 125))
        suffix_levels = (27, 27, 27, 26, 26, 26, 25, 25, 25, 25, 24, 24, 24, 24, 23,
                         24, 24, 24, 24, 24, 24, 24, 23, 23, 23, 23, 22, 21)
        base.prior.require(tuple(map(op, range(111, 139))) == suffix_graph
                           and tuple(levels[111:139]) == suffix_levels, "generated suffix graph or levels differ")
        schedule = local["value_schedule"]
        steps = tuple(schedule[i].rotations for i in range(127, 134))
        product = next(site for site in reference.switches if site.stage == "Attention" and site.site == 126)
        base.prior.require(steps == ((4,), (), (4,), (4,), (), (4, 4, 4, 4), ())
                           and product.offsets == offsets[110] == ROUTES,
                           "value and reciprocal routes differ")
        constants = tuple(F(unpack_from("<d", records[i - 3], 6)[0])
                          for i in range(111, 126) if op(i)[0] == 2)
        coefficient = np.frombuffer(records[137 - 3], "<f8", offset=6)
        base.prior.require(coefficient.size == U.SLOTS and np.all(coefficient == 1.9388229855976111),
                           "generated value coefficient differs")
        suffix = ClearSuffix(*map(endpoints, (110, 125, 137, 2)), constants, F(float(coefficient[0])))
        base.prior.require(tuple(sha256(data).hexdigest() for data in (suffix.v, suffix.x125)) ==
                           (reference.cut_digests[0], reference.cut_digests[2]), "generated suffix cut differs")
        x69, x73 = map(endpoints, (69, 73))
        for data in (x69, x73, x74, suffix.x110, suffix.x125, suffix.x137, suffix.v):
            lo, hi = residual._endpoints(data, U.SLOTS)
            base.prior.require(all(np.array_equal(*np.split(endpoint, 2)) for endpoint in (lo, hi)),
                               "generated suffix feature replicas differ")
        captured.append(ClearHead(reference.phase, reference.index, x75, x102, x74, x82,
                                  tuple(coefficients), suffix, x69, x73, score._capture(local)))

    previous = sys.getprofile()
    sys.setprofile(observe)
    try:
        report, _ = U._replay_candidate(staged, binding, candidate.wire, candidate, fourfold=True, delayed_value=True)
    finally:
        sys.setprofile(previous)
    base.prior.require(len(captured) == 6 and report["status"] == "deterministic-slack"
                       and report["sha256"] == base.prior.CLEAR_WIRE, "generated window head coverage differs")
    return tuple(captured)


def _up(n, d):
    return -(-n // d)


def _sqrt_up(x, y):
    return directed.ceil_sqrt(x*x + y*y)


def _clear_fixed(data):
    lo, hi = residual._endpoints(data, base.prior.SLOTS)
    output = []
    for a, b in zip(lo, hi, strict=True):
        an, ad = float(a).as_integer_ratio()
        bn, bd = float(b).as_integer_ratio()
        output.append((an * Q // ad, _up(bn * Q, bd)))
    return tuple(output)


def _weights(boxes):
    # Exact max|clear102| is at least the largest nearest-to-zero distance
    # in the expanded intervals. Each ratio also independently obeys <= 1.
    lower = max(max(a, -b, 0) for a, b in boxes)
    base.prior.require(lower > 0, "SSA102 weight normalization unresolved")
    return tuple(min(Q, _up(max(abs(a), abs(b)) * Q, lower)) for a, b in boxes)


def _eval_centered(coefficients, modulus):
    size = len(coefficients)
    base.prior.require(size == base.N and all(type(c) is int and abs(c) <= modulus // 2 for c in coefficients),
                       "centered synthetic polynomial extent or coefficient differs")
    order, stages, error = reciprocal._directed_plan(size)
    real, imag = directed.transform([c * Q // modulus for c in coefficients], order, stages)
    return real, imag, error


def _factors(boxes):
    # Scale to a31 before the triangle: a31*g94/a32 = a32/q32.
    numerator, denominator = 2 * A32, Q32
    factors = []
    for lo, hi in boxes:
        center = (lo + hi) // 2
        radius = max(center - lo, hi - center)
        factors.append((center * numerator // denominator, _up(radius * numerator, denominator) + 1))
    return tuple(factors)


def _component(r75, r94, t, dt):
    """Upper magnitudes in Q50, joint and separate; r75 upper for e75²."""
    x, y, e = r75
    u, v, f = r94
    abs75 = _sqrt_up(x, y) + e
    error = f + _up(abs(t) * e + dt * abs75, Q) + 2
    joint = _sqrt_up(u + t*x // Q, v + t*y // Q) + error
    separate = _sqrt_up(u, v) + f + _up((abs(t) + dt) * abs75, Q)
    return min(joint, separate), separate, abs75


def _effective(c0, c1, secret):
    # a31*g94*(r75/a32)^2 / S = r75^2/(q32*S). No cancellation credit
    # is assigned to c0 versus s*c1, or across different roots' secrets.
    raw75 = c0[2] + secret * c1[2]
    nonlinear = _up(raw75**2, Q * Q32 * secret)
    return c1[0] + _up(c0[0], secret) + nonlinear, c1[1] + _up(c0[1], secret) + nonlinear, nonlinear


def _route_maximum(values):
    # Each entry is one sign orbit: j+h wraps mod N/2, never mod slots.
    length = len(values)
    point = max(values)
    window = max(_up(sum(values[(j + offset) % length] for offset in ROUTES), len(ROUTES))
                 for j in range(length))
    return point, window


@dataclass(frozen=True)
class Budget:
    point: int
    mean: int
    separate_point: int
    separate_mean: int
    unweighted_active: int
    unweighted_inactive: int
    nonlinear: int


def _measure(head, components):
    factors = _factors(_clear_fixed(head.x75))
    weights = _weights(_clear_fixed(head.x102))
    active = np.tile(U._layout(head.phase.active_rows, head.phase.prefix)[1].ravel(),
                     base.prior.SLOTS // base.prior.STRIDE)
    roots = residual._slot_roots(base.N)
    c075, c175, c094, c194 = components
    metrics = {secret: [0] * 7 for secret in SECRETS}
    for reflected in (False, True):
        weighted = {secret: ([], []) for secret in SECRETS}
        for j, root in enumerate(roots):
            index = base.N - 1 - root if reflected else root
            slot = j % base.prior.SLOTS  # both 2048-slot halves, repeated 16 times
            t, dt = factors[slot]
            r075, r175, r094, r194 = ((r[index], i[index], e) for r, i, e in (c075, c175, c094, c194))
            c0, c1 = _component(r075, r094, t, dt), _component(r175, r194, t, dt)
            for secret in SECRETS:
                joint, separate, nonlinear = _effective(c0, c1, secret)
                joint_series, separate_series = weighted[secret]
                joint_series.append(_up(joint * weights[slot], Q))
                separate_series.append(_up(separate * weights[slot], Q))
                values = metrics[secret]
                bucket = 4 if active[slot] else 5
                values[bucket] = max(values[bucket], joint)
                values[6] = max(values[6], nonlinear)
        for secret, (joint, separate) in weighted.items():
            extremal = (*_route_maximum(joint), *_route_maximum(separate))
            metrics[secret][:4] = [max(a, b) for a, b in zip(metrics[secret][:4], extremal, strict=True)]
    return {secret: Budget(*values) for secret, values in metrics.items()}


def _sparse(modulus, ordinal, sign):
    terms = {0: sign * (modulus // (19 + ordinal)), 1: modulus // 11, base.N // 2: -(modulus // 16)}
    return tuple(terms.get(i, 0) for i in range(base.N))


def _concentrated(modulus, roots, amplitude):
    # Floating point only proposes centered integer coefficients. The
    # directed evaluator certifies the actual proposal, not this cosine.
    phase = (np.pi / base.N) * np.arange(base.N)
    wave = sum(np.cos((2 * root + 1) * phase) for root in roots)
    return tuple(round(float(v) * (modulus // amplitude)) for v in wave)


def _fixtures(head, ordinal, arm):
    base.prior.require(arm in ("sparse", "single", "cluster"), "unknown synthetic window arm")
    p0, q0 = _sparse(Q33, ordinal, 1), _sparse(Q32, ordinal, -1)
    if arm == "sparse":
        return p0, _sparse(Q33, ordinal, -1), q0, _sparse(Q32, ordinal, 1)
    weights = _weights(_clear_fixed(head.x102))
    peak = max(range(len(weights)), key=weights.__getitem__)
    # Use the last replica in the second 2048-slot half. It is the same
    # clear weight, but the residual need not repeat across replicas.
    peak = (peak % (base.prior.SLOTS // 2)) + (base.prior.SLOTS // 2)
    orbit = residual._slot_roots(base.N)
    j = len(orbit) - base.prior.SLOTS + peak
    roots = tuple(orbit[(j + h) % len(orbit)] for h in (ROUTES if arm == "cluster" else (0,)))
    p1 = _concentrated(Q33, roots, 128)
    q1 = _concentrated(Q32, roots, 112)
    return p0, tuple(-c for c in p1), q0, q1


def _generated_head(head, ordinal, arm):
    measured = tuple(_eval_centered(c, mod) for c, mod in
                     zip(_fixtures(head, ordinal, arm), (Q33, Q33, Q32, Q32), strict=True))
    return _measure(head, measured)


def _fixed(value):
    value *= Q
    return value.numerator // value.denominator, _up(value.numerator, value.denominator)


def _add(a, b):
    return a[0] + b[0], a[1] + b[1]


def _mul(a, b):
    products = tuple(x * y for x in a for y in b)
    return min(products) // Q, _up(max(products), Q)


def _mag(a):
    return max(map(abs, a))


def _poly_mul(a, b):
    out = [(0, 0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] = _add(out[i + j], _mul(x, y))
    return tuple(out)


@cache
def _factor_taylor(clear82, constants):
    """Signed Taylor coefficients of the checked SSA83–93→102 graph."""
    return _factor_stages(clear82, constants)[-1]


def _factor_stages(clear82, constants):
    c84, c85, c87, c88, c91, c92 = map(_fixed, constants)
    neg82 = -clear82[1], -clear82[0]
    x84 = (_add(neg82, c84), (-Q, -Q))
    x85 = (_add(x84[0], c85), x84[1])
    x86 = _poly_mul(x84, x84)
    x87 = (_add(x86[0], c87), *x86[1:])
    x88 = (_add(x87[0], c88), *x87[1:])
    x89 = _poly_mul(x85, x88)
    x90 = _poly_mul(x87, x87)
    x92 = (_add(_add(x90[0], c91), c92), *x90[1:])
    x93 = _poly_mul(x89, x92)
    return x84, x85, x86, x87, x88, x89, x90, x92, x93, _poly_mul(x93, x93)


def _positive_mul(a, b):
    return _up(a * b, Q)


def _polynomial_remainder(higher, radius):
    polynomial = 0
    for coefficient in reversed(higher):
        polynomial = coefficient + _positive_mul(polynomial, radius)
    return _positive_mul(polynomial, _positive_mul(radius, radius))


def _remainders(a, b, k, derivative, higher, same, total, own94):
    """Q50 upper bounds: pure numerator, pure factor, then their cross term."""
    factor = _polynomial_remainder(higher, total)
    square = _positive_mul(same, same)
    numerator_change = _positive_mul(2 * a, same) + square + own94
    factor_change = _positive_mul(derivative, total) + factor
    return (
        _positive_mul(k, _positive_mul(b, square)),
        _positive_mul(k, _positive_mul(_positive_mul(a, a), factor)),
        _positive_mul(k, _positive_mul(numerator_change, factor_change)),
    )


def _weighted_complex(value, coefficient):
    x, y, error = value
    lo, hi = coefficient
    center = (lo + hi) // 2
    uncertainty = max(center - lo, hi - center)
    radius = _up(abs(center) * error + uncertainty * (_sqrt_up(x, y) + error), Q) + 2
    return center * x // Q, center * y // Q, radius


def _combined_magnitude(*terms):
    x, y, error = map(sum, zip(*terms, strict=True))
    return _sqrt_up(x, y) + error


_COUPLED_DROPS = {69: (36, 128, 1), 75: (33, 128, -1), 94: (32, 112, 1)}


def _checked_public(public):
    base.prior.require(public is parameters.public_profile(), "mixed or unchecked pinned window profile")
    return public


def _drop_parameters(site, public):
    towers, _, sign = _COUPLED_DROPS[site]
    if public is None:
        return PRIMES[towers], SCALES[towers - 1], sign
    public = _checked_public(public)
    return public.q[towers - 1][0], public.scale(towers - 1), sign


@dataclass(frozen=True)
class DropFixture:
    site: int
    prime: int
    sign: int
    public: parameters.PublicProfile | None
    parts: tuple


def _rounding_orbit(fixture, roots, site, public):
    prime, scale, sign = _drop_parameters(site, public)
    base.prior.require(fixture.public is public, "mixed window fixture profile")
    base.prior.require((fixture.site, fixture.prime, fixture.sign) == (site, prime, sign),
                       "wrong window fixture site, limb or sign")

    def normalized(real, imag, error, root):
        return (-real[root] * scale.denominator // scale.numerator,
                -imag[root] * scale.denominator // scale.numerator,
                _up(error * scale.denominator, scale.numerator) + 2)

    return [tuple(normalized(*part, root) for part in fixture.parts) for root in roots]


@dataclass(frozen=True)
class CoupledBudget:
    point: int
    mean: int
    inactive_point: int
    inactive_mean: int
    numerator: int
    factor: int
    cross: int
    public: parameters.PublicProfile | None = None
    slots: tuple[int, ...] = ()


def _coupled_measure(head, components, public):
    c73, *constants, c101 = head.coefficients
    k = _fixed(64 * c101)
    x75, x82, x102 = map(_clear_fixed, (head.x75, head.x82, head.x102))
    # SSA69 goes through three doublings, the SSA73 plaintext multiplier
    # and the aligned SSA75 product with untouched x74.
    lift69 = [_mul(_fixed(8 * c73), a) for a in _clear_fixed(head.x74)]
    coefficients = []
    for a, z, b in zip(x75, x82, x102, strict=True):
        _, slope, *higher = _factor_taylor(z, tuple(constants))
        square = _mul(a, a)
        numerator = _mul(k, b)
        factor = _mul(_mul(k, square), slope)
        direct = _mul(_add(a, a), numerator)
        coefficients.append((_add(direct, factor), factor, numerator, _mag(a), _mag(b),
                             _mag(slope), tuple(map(_mag, higher))))
    slots = len(x75)
    active = np.tile(U._layout(head.phase.active_rows, head.phase.prefix)[1].ravel(), slots // base.prior.STRIDE)
    roots = residual._slot_roots(base.N)
    arms = ("coupled75+94", "via69", "joint") if public is None else ("joint",)
    extrema = {arm: [0] * 7 for arm in arms}
    slot_bounds = [0] * slots
    for orbit in (roots, tuple(base.N - 1 - r for r in roots)):
        e69, e75, e94 = (_rounding_orbit(components[site], orbit, site, public) for site in _COUPLED_DROPS)
        via69 = [tuple(_weighted_complex(part, lift69[j % slots]) for part in pair)
                 for j, pair in enumerate(e69)]
        zero = [(0, 0, 0), (0, 0, 0)]
        for arm in extrema:
            source = e75 if arm == "coupled75+94" else via69
            if arm == "joint":
                source = [tuple((x + u, y + v, e + f) for (x, y, e), (u, v, f) in zip(a, b, strict=True))
                          for a, b in zip(e75, via69, strict=True)]
            drop94 = e94 if arm != "via69" else [zero] * len(orbit)
            radii = [sum(s * _combined_magnitude(part) for s, part in zip((1, SECRET), pair, strict=True))
                     for pair in source]
            bounds = []
            for j, pair in enumerate(source):
                same, shifted, weight94, a, b, slope, higher = coefficients[j % slots]
                # Preserve same-root signed combination within each component;
                # other roots may have unrelated secret values and phases.
                linear = sum(s * _combined_magnitude(_weighted_complex(x, same), _weighted_complex(y, weight94))
                             for s, x, y in zip((1, SECRET), pair, drop94[j], strict=True))
                other = sum(radii[(j + h) % len(orbit)] for h in ROUTES[1:])
                linear += _positive_mul(_mag(shifted), other)
                own94 = sum(s * _combined_magnitude(p) for s, p in zip((1, SECRET), drop94[j], strict=True))
                remainder = _remainders(a, b, _mag(k), slope, higher, radii[j], radii[j] + other, own94)
                extrema[arm][4:] = [max(x, y) for x, y in zip(extrema[arm][4:], remainder, strict=True)]
                bounds.append(linear + sum(remainder))
            if public is not None:
                for j, bound in enumerate(bounds):
                    slot_bounds[j % slots] = max(slot_bounds[j % slots], bound)
            means = [_up(sum(bounds[(j + h) % len(orbit)] for h in ROUTES), len(ROUTES)) for j in range(len(orbit))]
            maxima = [max(bounds), max(means), max(v for j, v in enumerate(bounds) if not active[j % slots]),
                      max(v for j, v in enumerate(means) if not active[j % slots])]
            extrema[arm][:4] = [max(x, y) for x, y in zip(extrema[arm][:4], maxima, strict=True)]
    folded = tuple(slot_bounds) if public is not None else ()
    return {arm: CoupledBudget(*values, public=public, slots=folded) for arm, values in extrema.items()}


@cache
def _cluster_part(prime, roots, amplitude, sign):
    return _checked_fixture(tuple(sign * c for c in _concentrated(prime, roots, amplitude)), prime, 8193)


def _checked_fixture(words, prime, cap):
    base.prior.require(sum(map(abs, words)) <= prime * cap, "fixture all-root triangle cap exceeded")
    return _eval_centered(words, prime)


def _coupled_head(head, ordinal, *, public=None):
    # Deliberately cluster near maximal direct upstream leverage in the last
    # embedding replica. Centered-integer fixtures are independently chosen
    # at all three drops; no claim that one execution realizes this tuple.
    x74, x75, x102 = map(_clear_fixed, (head.x74, head.x75, head.x102))
    slot = max(range(len(x74)), key=lambda j: _mag(x74[j]) * _mag(x75[j]) * _mag(x102[j]))
    orbit = residual._slot_roots(base.N)
    j = len(orbit) - len(x74) + slot
    roots = tuple(orbit[(j + h) % len(orbit)] for h in ROUTES)
    components = {}
    for site, (_, amplitude, _) in _COUPLED_DROPS.items():
        prime, _, sign = _drop_parameters(site, public)
        parts = (_checked_fixture(_sparse(prime, ordinal, sign), prime, 1),
                 _cluster_part(prime, roots, amplitude, sign))
        components[site] = DropFixture(site, prime, sign, public, parts)
    return _coupled_measure(head, components, public)


@cache
def _reciprocal_taylor(clear110, constants):
    values = {110: (clear110, (Q, Q))}
    scalars = iter(map(_fixed, constants))
    for ssa, (op, left, right) in enumerate(RECIPROCAL, 111):
        a = values[left]
        if op == 1:
            result = _poly_mul(a, values[right])
        elif op == 2:
            result = (_add(a[0], next(scalars)), *a[1:])
        else:  # Verified graph has only one negation, SSA111.
            result = tuple((-hi, -lo) for lo, hi in a)
        values[ssa] = result
    result = values[125]
    base.prior.require(len(result) == 16 and result[-1][0] == -Q == result[-1][1],
                       "generated reciprocal degree differs")
    return result


def _route_support(weights, point, total):
    """Support bound for |e_j| <= point and sum |e_j| <= total (Q50)."""
    charge = 0
    for weight in sorted(weights, reverse=True):
        amount = min(total, point)
        charge += weight * amount
        total -= amount
    return _up(charge, Q)


def _suffix_point(clear_i, clear_t, slope, higher, route_gain, point, total):
    """Shared linear coefficient, pure reciprocal remainder, product cross term."""
    terms = tuple(_mag(_add(_mul(clear_i, gain), _mul(clear_t, slope))) for gain in route_gain)
    delta_t = _route_support(map(_mag, route_gain), point, total)
    remainder = _polynomial_remainder(tuple(map(_mag, higher)), total)
    delta_i = _positive_mul(_mag(slope), total) + remainder
    return (_route_support(terms, point, total), _positive_mul(_mag(clear_t), remainder),
            _positive_mul(delta_t, delta_i), delta_i)


def _suffix_slot_point(clear_i, clear_t, slope, higher, route_gain, radii, norm_point, norm_total):
    """Per-route sup plus a separate shared point/aggregate budget for L2 noise."""
    terms = tuple(_mag(_add(_mul(clear_i, gain), _mul(clear_t, slope))) for gain in route_gain)

    def support(weights):
        local = _up(sum(w * r for w, r in zip(weights, radii, strict=True)), Q)
        return local + _route_support(weights, norm_point, norm_total)

    total = sum(radii) + norm_total
    delta_t = support(tuple(map(_mag, route_gain)))
    remainder = _polynomial_remainder(tuple(map(_mag, higher)), total)
    delta_i = _positive_mul(_mag(slope), total) + remainder
    return support(terms), _positive_mul(_mag(clear_t), remainder), _positive_mul(delta_t, delta_i), delta_i


def _iter_suffix_slots(suffix):
    x110, x125, x137, v = map(_clear_fixed, (suffix.x110, suffix.x125, suffix.x137, suffix.v))
    scaled_v = tuple(_mul(_fixed(8 * suffix.c137), value) for value in v)
    slots = len(v)
    base.prior.require(all(len({h % modulus for h in ROUTES}) == 8 for modulus in (slots, base.N // 2))
                       and (base.N // 2) % slots == 0, "suffix routing aliases differ")
    for j, (x, i, t) in enumerate(zip(x110, x125, x137, strict=True)):
        _, slope, *higher = _reciprocal_taylor(x, suffix.constants)
        indices = tuple((j + h) % slots for h in ROUTES)
        yield (i, t, slope, higher, tuple(scaled_v[h] for h in indices)), indices


def _suffix_slot_radius(clear, radii, norm_point, norm_total):
    base.prior.require(len(radii) == len(_clear_fixed(clear.suffix.v)), "slotwise W coverage differs")
    worst = 0
    for args, indices in _iter_suffix_slots(clear.suffix):
        linear, nonlinear, cross, _ = _suffix_slot_point(
            *args, tuple(radii[h] for h in indices), norm_point, norm_total)
        worst = max(worst, linear + nonlinear + cross)
    return F(worst, Q)


def _suffix_radii(clear, audited, budget):
    return _suffix_radii_at(clear, audited, *_window_bounds(budget))


def _window_bounds(budget):
    return budget.point, min(len(ROUTES) * budget.point, len(ROUTES) * budget.mean)


def _suffix_radii_at(clear, audited, point, total):
    suffix = clear.suffix
    # Both sign orbits and every replica use these clear coefficients. The
    # error budget already maximized over both full N/2 orbits with no mask.
    # Only clear features alias mod slots; the eight errors remain distinct
    # mod N/2, including across a replica boundary.
    coupled = delta_i = 0
    for args, _ in _iter_suffix_slots(suffix):
        linear, nonlinear, cross, reciprocal_radius = _suffix_point(*args, point, total)
        coupled = max(coupled, linear + nonlinear + cross)
        delta_i = max(delta_i, reciprocal_radius)
    # Generic independent sup propagation: lose value route concentration
    # and the shared signed coefficients, keep the same SSA110 radius.
    cap_v, _, cap_i, _, _, cap_t, _ = audited.caps
    delta_t_generic = 8 * abs(suffix.c137) * len(ROUTES) * cap_v * F(point, Q)
    generic = base._product(cap_t, delta_t_generic, cap_i, F(delta_i, Q))
    return generic, F(coupled, Q)


def _row_increments(replay, projected):
    """Sum both heads and normalize once, matching the generated clear replay."""
    increments = []
    for left, right, bounds in zip(replay.heads[::2], replay.heads[1::2],
                                   zip(projected[::2], projected[1::2], strict=True), strict=True):
        base.prior.require(left.phase == right.phase and (left.index, right.index) == (0, 1),
                           "generated suffix head pair differs")
        extras = tuple(sum(arm) / 4 for arm in zip(*bounds, strict=True))
        increments.extend((extras,) * left.phase.active_rows)
    return increments


def _suffix_rows(replay, head_bounds):
    projected = [
        tuple(replay.projections[head.index].weight_l2 * bound for bound in bounds)
        for head, bounds in zip(replay.heads, head_bounds, strict=True)
    ]
    return tuple(tuple(clear + extra for extra in extras)
                 for clear, extras in zip(replay.clear_rows, _row_increments(replay, projected), strict=True))


@dataclass(frozen=True)
class ChargedRow:
    ideal: F
    projection_charge: F
    skip_charge: F

    @property
    def total(self):
        return self.ideal + self.projection_charge + self.skip_charge


def _charged_rows(replay, coupled, additional=F(0)):
    """Apply the existing projection and skip charges conditionally."""
    additional = base._snapshot_radius(additional, "additional SSA138 radius must be exact and nonnegative")
    projected = []
    for head, bound in zip(replay.heads, coupled, strict=True):
        projection = replay.projections[head.index]
        radius = bound + additional
        ideal = projection.weight_l2 * radius
        projected.append((ideal, base._project(head, projection, radius) - ideal))
    # Same independent fourfold skip charge as base._conditional_rows.
    skip = (base.prior.ROW_NORM * base.E + 39 * base.N / base.D) / 4
    return tuple(ChargedRow(clear + ideal, charge, skip) for clear, (ideal, charge) in
                 zip(replay.clear_rows, _row_increments(replay, projected), strict=True))


def _charged_headroom(replay, coupled):
    """Largest uniform additional SSA138 radius in shared grid units."""
    coupled = tuple(coupled)

    def cost(additional):
        return max(row.total for row in _charged_rows(replay, coupled, additional))

    if cost(0) > GATE:
        return None
    # Projection sensitivity alone crosses the gate at this upper bracket:
    # _project is affine with slope (1 + DRIFT) * encoded_l2 per head.
    sensitivity = (1 + base.DRIFT) * sum(p.encoded_l2 for p in replay.projections) / 4
    high = base._ceil_units(GATE / sensitivity) + 1
    return base.prior.floor_cap(cost, base.UNIT, high, target=GATE)


def _polynomial_extent(coefficients, radius):
    extent = 0
    for coefficient in reversed(coefficients):
        extent = _mag(coefficient) + _positive_mul(extent, radius)
    return extent


@dataclass(frozen=True)
class FixtureEnvelope:
    caps: tuple[F, F, F]
    w: F
    d75: F = F(0)
    drop94: F = F(0)
    e74: F = F(0)
    e75: F = F(0)
    e94: F = F(0)
    factor_errors: tuple[F, ...] = ()
    aligned73: F = F(0)


def _fixture_envelope(clear, public, *, drift, encoder, early_rounding):
    public = _checked_public(public)
    c73, *constants, c101 = clear.coefficients
    base.prior.require(SECRET == base.S, "fixture secret differs")
    # _checked_fixture verifies these coefficient L1 caps on the integer
    # fixtures themselves; the cosine proposal does not justify the bound.
    drop69, drop75, drop94 = (F(1 + SECRET * 8193) / _drop_parameters(site, public)[1]
                             for site in _COUPLED_DROPS)
    x74, x75, x82 = map(_clear_fixed, (clear.x74, clear.x75, clear.x82))
    cap74 = F(max(map(_mag, x74)), Q)
    cap75 = F(max(map(_mag, x75)), Q)
    # SSA69 contribution plus independent SSA75; each H has eight terms.
    d = abs(8 * c73) * cap74 * drop69 + drop75
    h = _up(8 * d.numerator * Q, d.denominator)
    numerator = (cap75 + d)**2 + drop94
    k = abs(64 * c101)
    if not (drift or encoder or early_rounding):
        factor = F(max(_polynomial_extent(_factor_taylor(z, tuple(constants)), h) for z in x82), Q)
        return FixtureEnvelope((numerator, k * numerator, factor), F(0))

    extents = (0,) * 10
    for z in x82:
        polys = _factor_stages(z, tuple(constants))
        extents = tuple(max(old, _polynomial_extent(poly, h)) for old, poly in zip(extents, polys, strict=True))
    factor = F(extents[-1], Q)

    def gain(error, reference, delta):
        return (1 + delta) * error + abs(delta) * reference

    def product(out, x, ex, y, ey, reference):
        return gain(base._product(x, ex, y, ey), reference, public.product_drift(out + 1) if drift else 0)

    def align(source, target, extent, error):
        delta = public.alignment_drift(source, target, public.scalar(source, target)) if drift else 0
        rounding = (_remainder_split("generic", public.scale(target))[1] * base._routed_l2((0,))
                    if early_rounding else 0)
        return gain(error, extent, delta) + rounding

    cap69 = F(max(map(_mag, _clear_fixed(clear.x69))), Q)
    e69 = gain(0, cap69, public.product_drift(36) if drift else 0)
    # SSA73 encodes a packed scalar. Apply its error to the perturbed SSA72
    # before applying the separate rescale drift at SSA73.
    cap72 = 8 * (cap69 + drop69)
    enc73 = base.E if encoder else 0
    cap73 = abs(c73) * cap72
    e73 = gain(abs(c73) * 8 * e69 + enc73 * (cap72 + 8 * e69), cap73,
               public.product_drift(35) if drift else 0)
    e74 = gain(0, cap74, public.product_drift(34) if drift else 0)
    aligned73 = align(34, 33, cap73, e73)
    e75 = product(32, cap73, aligned73, cap74, e74, cap75 + d - drop75)
    a = cap75 + d
    en = product(31, a, e75, a, e75, a**2)

    a84, a85, a86, a87, a88, a89, a90, a92, a93, _ = (F(x, Q) for x in extents)
    e82 = 8 * e75
    e86 = product(31, a84, e82, a84, e82, a86)
    e85_aligned = align(32, 31, a85, e82)
    e89 = product(30, a85, e85_aligned, a88, e86, a89)
    e90 = product(30, a87, e86, a87, e86, a90)
    e93 = product(29, a89, e89, a92, e90, a93)
    # SSA102's Q29 -> Q28 drift is charged by _weight_split, not here.
    # Keep only the extra unit-reference square response in the overlay.
    ef = base._product(a93, e93, a93, e93)
    extra_w = k * base._product(numerator, en, factor, ef)
    # The clear SSA73 reference excludes the coupled SSA69 fixture drop.
    scalar_gain = 1 + (public.product_drift(35) if drift else 0)
    align_gain = 1 + (public.alignment_drift(34, 33, public.scalar(34, 33)) if drift else 0)
    baseline73 = aligned73 + align_gain * scalar_gain * abs(8 * c73) * drop69
    return FixtureEnvelope((numerator + en, k * (numerator + en), factor + ef), extra_w,
                           d, drop94, e74, e75, en, (e82, e85_aligned, e86, e86, e86, e89, e90, e90, e93, ef),
                           baseline73)


def _fixture_factor_caps(clear, public, *, drift, encoder, early_rounding):
    result = _fixture_envelope(clear, public, drift=drift, encoder=encoder, early_rounding=early_rounding)
    return result.caps, result.w


def _remainder_split(mode, out_scale):
    """Return an all-root sup and a whole-root L2. C=0 retains c0."""
    if mode == "zero":
        return 0, 0
    if mode == "generic":
        return 0, wrap.ROUND / out_scale
    return reciprocal._centered_alignment_sup(mode) * base.D / out_scale, 0


def _increment_product(x, y, dx, dy):
    """Q50 linear radius and residual around an already perturbed reference."""
    a, baseline_x = x
    b, baseline_y = y
    lx, rx = dx
    ly, ry = dy
    total_x, total_y = lx + rx, ly + ry
    linear = _positive_mul(a, ly) + _positive_mul(b, lx)
    residual = (_positive_mul(a, ry) + _positive_mul(b, rx)
                + _positive_mul(baseline_x, total_y) + _positive_mul(baseline_y, total_x)
                + _positive_mul(total_x, total_y))
    return linear, residual


def _increment_gain(increment, drift):
    linear, residual = increment
    return linear, residual + _positive_mul(drift, linear + residual)


@dataclass(frozen=True)
class EarlySlot:
    x74: int
    shared75: int
    shifted75: int
    direct89: int
    numerator_in: tuple[int, int]
    numerator: tuple[int, int]
    factor: tuple[tuple[int, int], ...]
    shared: int


def _alignment_coefficients(x74, a, x94, x102, slope, x88, x92, x93):
    shifted = _mul(x94, slope)
    direct = _mul(_add(a, a), x102)
    direct89 = _mul(_mul(x94, _add(x93, x93)), _mul(x92, x88))
    common = _add(direct, shifted)
    return _mag(_mul(common, x74)), _mag(shifted), _mag(direct89), _mag(common)


@cache
def _early_slots(clear, public):
    envelope = _fixture_envelope(clear, public, drift=True, encoder=True, early_rounding=False)
    _, *constants, c101 = clear.coefficients
    d75, e75, drop94, e94 = (_fixed(x)[1] for x in (envelope.d75, envelope.e75, envelope.drop94, envelope.e94))
    h = 8 * d75
    errors = tuple(_fixed(error)[1] for error in envelope.factor_errors)
    slots = []
    for x74, a, z in zip(*map(_clear_fixed, (clear.x74, clear.x75, clear.x82)), strict=True):
        polynomials = _factor_stages(z, tuple(constants))
        x94 = _mul(a, a)
        x102, slope, *_ = polynomials[-1]
        x88, x92, x93 = (polynomials[i][0] for i in (4, 7, 8))
        stages = tuple((_mag(poly[0]), _positive_mul(h, _polynomial_extent(poly[1:], h)) + overlay)
                       for poly, overlay in zip(polynomials, errors, strict=True))
        shared75, shifted75, direct89, shared = _alignment_coefficients(x74, a, x94, x102, slope, x88, x92, x93)
        slots.append(EarlySlot(_mag(x74), shared75, shifted75, direct89,
                                (_mag(a), d75 + e75),
                                (_mag(x94), _positive_mul(2 * _mag(a) + d75, d75) + drop94 + e94), stages, shared))
    return envelope, _mag(_fixed(64 * c101)), tuple(slots)


def _early_alignment(public, source, target, mode):
    scalar = public.scalar(source, target)
    drift = _mag(_fixed(public.alignment_drift(source, target, scalar)))
    remainder, norm = _remainder_split(mode, public.scale(target))
    base.prior.require(not norm, "early alignment requires a centered sup cap or true zero")
    return _fixed(F(remainder))[1], drift


def _switch_at(public, towers, scale):
    q, p = (tuple(modulus for modulus, _ in basis) for basis in (public.q[:towers], public.p))
    return wrap._switch_numerator(q, p) / scale


@dataclass(frozen=True)
class EarlyNoise:
    e54: F
    e68: F
    c73: int | str
    rotation: F | str | None  # generic, uniform diagnostic, or externally routed


def _early_noise_charges(public, noise):
    """Named injections in output-scale units; omit only in the matched zero control."""
    if noise is None:
        return {}
    charges = {i: _switch_at(public, n, public.q[n - 1][0] * public.scale(n - 1)) for i, n in EARLY_RELIN}
    for i, n in EARLY_DROP:
        sup, norm = _remainder_split(noise.c73 if i == 73 else "generic", public.scale(n))
        # Each real coefficient polynomial has conjugate pairs of equal
        # magnitude. These are whole-root L2 bounds (not one-orbit L2).
        charges[i] = charges.get(i, 0) + sup + base._routed_l2((0,)) * norm
    for i in EARLY_ADD:
        charges[i] = base.E
    return {i: _fixed(e)[1] for i, e in charges.items()}


def _valid_routed_row(row, slots):
    return (type(row) is tuple and len(row) == slots
            and all(type(radius) is int and radius >= 0 for radius in row))


def _early_rotation_radii(public, noise, routed82, slots):
    """Q50 SSA82 radii after routing, folded by max over every physical replica.

    The supplying arm must route at full orbit extent before folding by
    j % slots, and cover both signs (or prove conjugate-magnitude symmetry).
    These are conditional radii, not evidence of that calculation.
    """
    if noise is None or noise.rotation is not None:
        base.prior.require(routed82 is None, "cannot combine routed and uniform SSA82 charges")
        if noise is None:
            return (0,) * slots
        per_switch = (_switch_at(public, 32, public.scale(32)) if noise.rotation == "generic"
                      else base._snapshot_radius(noise.rotation, "expected exact nonnegative physical-switch cap"))
        uses = sum(n for _, _, n in EARLY_ROUTES)
        return (_fixed(per_switch)[1] * uses,) * slots
    base.prior.require(_valid_routed_row(routed82, slots),
                       "missing or invalid all-replica routed SSA82 radii")
    return routed82


def _score_product_overlay(slot, a, b, eta_a, eta_b, gains):
    k, alpha, alpha_error, beta = gains
    du, dv = slot.squared54, slot.squared68

    def difference(x, y):
        return _mag(_add(x, (-y[1], -y[0])))

    via_a = (_positive_mul(b, difference(alpha, k) + alpha_error)
             + _positive_mul(eta_b, _mag(alpha) + alpha_error))
    via_b = _positive_mul(a, difference(beta, (Q, Q))) + _positive_mul(eta_a, _mag(beta))
    mixed = difference(_mul(alpha, beta), k) + _positive_mul(alpha_error, _mag(beta))
    return (slot.coupled75 + _positive_mul(via_a, du) + _positive_mul(via_b, dv)
            + _positive_mul(mixed, _positive_mul(du, dv)))


def _early_input_increments(clear, public, envelope, noise, charges, r75, drift75, *, score_slots=None):
    """Additional SSA75 perturbations around the already perturbed fixture."""
    c73 = abs(clear.coefficients[0])
    scale_gain73 = (1 + public.product_drift(35)) * (1 + public.alignment_drift(34, 33, public.scalar(34, 33)))
    align_gain = 1 + public.alignment_drift(34, 33, public.scalar(34, 33))
    gain69, gain74 = (_fixed(1 + public.product_drift(n))[1] for n in (36, 34))
    via69 = _fixed(8 * (c73 + base.E) * scale_gain73)[1]
    via73 = _fixed(align_gain)[1]
    e54, e68 = (_fixed(base._snapshot_radius(e, "expected exact nonnegative upstream radius"))[1]
                for e in (noise.e54, noise.e68))
    baseline73, baseline74 = (_fixed(x)[1] for x in (envelope.aligned73, envelope.e74))
    result = []
    clear_slots = tuple(zip(*map(_clear_fixed, (clear.x69, clear.x73, clear.x74)), strict=True))
    base.prior.require(score_slots is None or (len(score_slots) == len(clear_slots) and e54 == e68 == 0),
                       "score replacement requires all slots and zero independent cut charges")
    if score_slots is not None:
        c = clear.coefficients[0]
        alpha = 8 * (1 + public.product_drift(36)) * scale_gain73
        score_gains = (_fixed(8 * c), _fixed(alpha * c), _fixed(abs(alpha) * base.E)[1],
                       _fixed(1 + public.product_drift(34)))
    for j, (x69, x73, x74) in enumerate(clear_slots):
        squared54 = _positive_mul(2 * directed.ceil_sqrt(_mag(x69) * Q) + e54, e54)
        squared68 = _positive_mul(2 * directed.ceil_sqrt(_mag(x74) * Q) + e68, e68)
        da = _positive_mul(via69, _positive_mul(gain69, squared54) + charges[69])
        # SSA73's drop is after its encoded scalar product. Only the
        # subsequent alignment gain applies to this new rounding error.
        da += _positive_mul(via73, charges[73])
        db = _positive_mul(gain74, squared68) + charges[74]
        # The product radius includes mixing with r75 and the fixture.
        increment = _increment_product((_mag(x73), baseline73), (_mag(x74), baseline74),
                                       (r75, da), (0, db))
        if score_slots is not None:
            # Overlay the coupled unit SSA75 increment. Relative to the
            # unit A=k*z², B=y², the actual factors change by alpha*d(z²)
            # and beta*d(y²), with additional baseline errors eta_a/eta_b.
            # Bound just the leftover products after the signed unit increment.
            extra = _score_product_overlay(score_slots[j], _mag(x73), _mag(x74),
                                           baseline73 + r75 + da, baseline74 + db, score_gains)
            increment = increment[0], increment[1] + extra
        result.append(_increment_gain(increment, drift75))
    return tuple(result)


def _early_alignment_window(clear, public, modes, *, noise=None, routed82=None, score_slots=None):
    public = _checked_public(public)
    envelope, k, slots = _early_slots(clear, public)
    mode75, mode89 = modes
    r75, _ = _early_alignment(public, 34, 33, mode75)
    r89, align89 = _early_alignment(public, 32, 31, mode89)
    rotation82 = _early_rotation_radii(public, noise, routed82, len(slots))
    base.prior.require(score_slots is None or noise is not None, "score replacement requires downstream charges")
    if noise is None and r75 == r89 == 0:
        return (envelope.caps, envelope.w), (0, 0), (0,) * len(slots)
    charges = _early_noise_charges(public, noise)
    g75, g86, g89, g90, g93, g94 = (_mag(_fixed(public.product_drift(q))) for q in (33, 32, 31, 31, 30, 32))
    e74 = _fixed(envelope.e74)[1]
    # r75 is injected after alignment but before multiplication by SSA74.
    if noise is None:
        input75 = tuple(_increment_gain((_positive_mul(s.x74, r75), _positive_mul(e74, r75)), g75) for s in slots)
    else:
        input75 = _early_input_increments(clear, public, envelope, noise, charges, r75, g75, score_slots=score_slots)
        # Once SSA75 has executed, both consumers see the same local error,
        # irrespective of its sources. Use its full radius with the signed
        # joint derivative; the stage baselines retain the fixture cross terms.
        input75 = tuple((linear + residual + charges[75], 0) for linear, residual in input75)

    def inject(increment, *sites):
        linear, residual = increment
        return linear, residual + sum(charges.get(site, 0) for site in sites)

    point = []
    cap_x = cap_y = 0
    size = len(slots)
    for j, slot in enumerate(slots):
        routed = tuple(input75[(j + offset) % size] for offset in ROUTES)
        h = tuple(map(sum, zip(*routed, strict=True)))
        # Already routed to this SSA82 destination. Its linear response is
        # factor-only, like shifted SSA75, with no extra multiplicities.
        h = h[0] + rotation82[j], h[1]
        a84, a85, _, a87, a88, a89, _, a92, a93, b = slot.factor
        e84 = inject(h, 84)
        e86 = inject(_increment_gain(_increment_product(a84, a84, e84, e84), g86), 86)
        la, ra = _increment_gain(inject(e84, 85), align89)
        e87 = inject(e86, 87)
        e89 = inject(_increment_gain(_increment_product(a85, a88, (la + r89, ra), inject(e87, 88)), g89), 89)
        e90 = inject(_increment_gain(_increment_product(a87, a87, e87, e87), g90), 90)
        e93 = inject(_increment_gain(_increment_product(a89, a92, e89, inject(e90, 91, 92)), g93), 93)
        dy = _increment_product(a93, a93, e93, e93)
        a = slot.numerator_in
        dx = inject(_increment_gain(_increment_product(a, a, input75[j], input75[j]), g94), 94)
        _, remainder = _increment_product(slot.numerator, b, dx, dy)
        # The local numerator and factor use the same r75 at this root:
        # combine their signed coefficients before taking magnitude. Other
        # routes and the independent SSA89 remainder have only sup caps.
        same = (_positive_mul(slot.shared75, r75) if noise is None
                else _positive_mul(slot.shared, input75[j][0]))
        linear = (same
                  + _positive_mul(slot.shifted75, h[0] - input75[j][0])
                  + _positive_mul(slot.direct89, r89))
        point.append(_positive_mul(k, linear + remainder))
        cap_x = max(cap_x, sum(dx))
        cap_y = max(cap_y, sum(dy))
    total = max(sum(point[(j + offset) % size] for offset in ROUTES) for j in range(size))
    x, left, right = envelope.caps
    caps = (x + F(cap_x, Q), left + F(_positive_mul(k, cap_x), Q), right + F(cap_y, Q))
    return (caps, envelope.w), (max(point), total), tuple(point)


def _q29_switch_l2(public, digits):
    # Conditional unsigned-lift bound, same ordered-digit derivation as
    # reciprocal._digit_noise. Q29's second digit has TWO limbs.
    base.prior.require(digits == (27, 2), "explicit Q29 HYBRID (27, 2) assumption required")
    base.prior.require(public.scale(29) >= base.D, "pinned Q29 raw scale below D²")
    return _switch_at(public, 29, public.q[28][0] * public.scale(28))


def _weight_split(caps, modes, public, q29_switch):
    numerator, left, right = caps
    u, v, alignment = (_remainder_split(mode, public.scale(out))
                       for mode, out in zip(modes, (30, 28, 28), strict=True))
    drift101 = public.product_drift(31)
    drift102 = public.product_drift(29)
    drift_align = public.alignment_drift(30, 28, public.scalar(30, 28))
    # SSA101 packed scalar encoding, rescale Q31 -> Q30, then centered
    # Q30 -> Q28 alignment. SSA102 Q29 -> Q28 square/relinearize/rescale.
    u_sup = (1 + drift_align) * ((1 + drift101) * 64 * numerator * base.E + abs(drift101) * left + u[0])
    u_sup += abs(drift_align) * left + alignment[0]
    u_l2 = (1 + drift_align) * u[1] + alignment[1]
    v_sup = abs(drift102) * right + v[0]
    v_l2 = q29_switch + v[1]
    return _product_split(left, right, (u_sup, u_l2), (v_sup, v_l2))


def _product_split(left, right, u, v):
    """Bound B*u + L*v + u*v with complex sup/L2, charging all mixed terms."""
    us, un = u
    vs, vn = v
    sup = base._product(left, us, right, vs)
    # Either L2 operand has all-root sup <= its whole-root L2 / sqrt(2)
    # for a real-coefficient ciphertext and conjugate-paired roots.
    norm = (right + vs) * un + (left + us) * vn + base._routed_l2((0,)) * un * vn
    return sup, norm


def _add_weight_split(budget, sup, norm, early=(0, 0)):
    point, total = _window_bounds(budget)
    local = sup + base._routed_l2((0,)) * norm
    point += early[0] + _up(local.numerator * Q, local.denominator)
    routed = len(ROUTES) * sup + base._routed_l2(ROUTES) * norm
    total += early[1] + _up(routed.numerator * Q, routed.denominator)
    return point, min(len(ROUTES) * point, total)


def _inflate_reciprocal(head, total):
    window = head.reciprocal[110 - 104]
    errors = {110: total}
    caps = {110: window.clear}
    nodes = list(head.reciprocal[:110 - 104])
    for node in head.reciprocal[110 - 104:]:
        if node.ssa != 110:
            result = errors[node.left]
            if node.opcode == 1:
                result = base._product(caps[node.left], result, caps[node.rhs], errors[node.rhs])
            else:
                base.prior.require(node.opcode in (2, 4), "inflated reciprocal operation differs")
            errors[node.ssa] = base._ceil_units(result) * base.UNIT
            caps[node.ssa] = node.clear
        nodes.append(replace(node, clear=node.clear + errors[node.ssa]))
    return tuple(nodes)


@dataclass(frozen=True)
class SensitivityHead:
    coupled: F
    head: base.Head
    inverse_radius: F

    def radius(self, v_radius):
        # The retained W drop serves only the value arm. Its rounding goes
        # to eight distinct roots, while its gain error is a sup.
        drift = base.DRIFT * self.head.caps[1]
        r = base._round_l2()
        # Use full point R for wrap, and only the routed equivalent for
        # the final error. The full-R call is a check, not a second charge.
        base._context(self.head, (v_radius, drift + r, self.inverse_radius))
        w_radius = drift + base._routed_l2(ROUTES) * r / len(ROUTES)
        return self.coupled + base._context(self.head, (v_radius, w_radius, self.inverse_radius))


def _sensitivity_head(clear, head, budget, fixture_caps, modes, *, public, q29_switch, early=(0, 0), slots=None):
    base.prior.require(budget.public is _checked_public(public), "mixed window sensitivity profile")
    factor_caps, overlay_w = fixture_caps
    sup, norm = _weight_split(factor_caps, modes, public, q29_switch)
    sup += overlay_w
    norm += reciprocal._switch_l2()
    point, total = _add_weight_split(budget, sup, norm, early)
    reciprocal._centered(max(*factor_caps, head.reciprocal[110 - 104].clear + F(total, Q),
                             head.caps[1] + F(point, Q)))
    _, global_coupled = _suffix_radii_at(clear, head, point, total)
    coupled = global_coupled
    if slots is not None:
        # Each folded fixture slot covers every physical replica and both
        # conjugate orbits. Do not identify the errors on distinct routes.
        sup_q = _fixed(F(sup))[1]
        radii = tuple(fixture + local + sup_q for fixture, local in zip(budget.slots, slots, strict=True))
        norm_point = _fixed(base._routed_l2((0,)) * norm)[1]
        norm_total = min(len(ROUTES) * norm_point, _fixed(base._routed_l2(ROUTES) * norm)[1])
        coupled = _suffix_slot_radius(clear, radii, norm_point, norm_total)
    point, total = F(point, Q), F(total, Q)
    v, w, _, raw, z, t, y = head.caps
    nodes = _inflate_reciprocal(head, total)
    caps = (v, w + point, nodes[-1].clear, raw + v * point, z + v * total,
            t + 8 * abs(clear.suffix.c137) * v * total, y + global_coupled)
    perturbed = replace(head, caps=caps, reciprocal=nodes)
    switches = reciprocal._window_switches(head)
    window_noise = reciprocal._switch_l2() * sum(base._routed_l2(s.offsets) for s in switches)
    drop110 = base._rescale(nodes[110 - 104].clear, window_noise)
    # The routed W perturbation already went through the directed reciprocal
    # polynomial; propagate only the new reciprocal-window noise here.
    inverse = base._reciprocal_radius(perturbed, 0, 0, window_radius=drop110)
    return SensitivityHead(coupled, perturbed, inverse)


def _sensitivity_rows(replay, heads, v_radius):
    radii = tuple(head.radius(v_radius) for head in heads)
    # Projection uses the original clear caps plus the total SSA138 radius
    # exactly once. The inflated caps belong only to the additive suffix.
    return tuple(row.total for row in _charged_rows(replay, radii))


def _value_headroom(replay, heads):
    def cost(v):
        return max(_sensitivity_rows(replay, heads, v))

    if cost(0) > GATE:
        return None
    return base.prior.floor_cap(cost, base.UNIT, 10**9, target=GATE)


def _sensitivity_inputs(replay, clear, budgets, public, *, drift, encoder, early_rounding=False):
    caps = (_fixture_factor_caps(head, public, drift=drift, encoder=encoder, early_rounding=early_rounding)
            for head in clear)
    return tuple(zip(clear, replay.heads, budgets, caps, strict=True))


def _early_alignment_rows(replay, clear, budgets, public, q29_switch, modes, *, slotwise=False,
                          noise=None, routed82=None, score_switches=None):
    """Accept per-head routed radii in generated replay (prefix, head) order."""
    base.prior.require(routed82 is None or slotwise, "routed SSA82 radii require the slotwise suffix")
    use_routed = noise is not None and noise.rotation is None
    base.prior.require((routed82 is not None) == use_routed,
                       "routed SSA82 radii must match the rotation mode")
    if use_routed:
        base.prior.require(type(routed82) is tuple and len(routed82) == 6
                           and all(_valid_routed_row(row, routed.PERIOD) for row in routed82),
                           "expected six exact routed SSA82 rows of 4096 nonnegative Q50 integers")
        base.prior.require(len(replay.heads) == 6, "expected six replay heads for routed SSA82 radii")
    else:
        routed82 = (None,) * len(replay.heads)
    if score_switches is not None:
        from examples.benchmarks import openfhe_q54_execution_error_score as score

        base.prior.require(type(score_switches) is bool and slotwise and noise is not None
                           and noise.e54 == noise.e68 == 0,
                           "score replacement requires a switch mode, slotwise suffix and no independent cut charges")
        base.prior.require(clear is _clear_heads(), "score replacement requires the generated clear heads")
        replay = base._trusted_replay(replay)
    heads = []
    for generated, head, budget, radii in zip(clear, replay.heads, budgets, routed82, strict=True):
        score_slots = None if score_switches is None else score._slot_bounds(generated, score_switches)
        caps, early, slots = _early_alignment_window(generated, public, modes, noise=noise, routed82=radii,
                                                    score_slots=score_slots)
        heads.append(_sensitivity_head(generated, head, budget, caps, (500, 500, 500),
                                       public=public, q29_switch=q29_switch, early=early,
                                       slots=slots if slotwise else None))
    return _sensitivity_rows(replay, heads, F(1, 10**5))


def _sensitivity(replay, clear, budgets, *, public, q29_digits):
    q29_switch = _q29_switch_l2(_checked_public(public), q29_digits)
    inputs = _sensitivity_inputs(replay, clear, budgets, public, drift=True, encoder=True)
    print("Pinned generated local and suffix sensitivity with upstream gain drift and c73 encoder charge; "
          "conditional Q29 HYBRID (27, 2), matching key layout and coefficient noise ≤39, S=4096.")
    print("Modes at SSA101 drop, SSA102 drop, q29 alignment; zero removes only the named remainder, "
          "C=0 retains c0. Rows are upper bounds (ceil in 1e-12).")
    profiles = [
        ("zero", "zero", "zero"), (0, 0, 0),
        ("generic", "zero", "zero"), ("zero", "generic", "zero"), ("zero", "zero", "generic"),
        (500, "zero", "zero"), ("zero", 500, "zero"), ("zero", "zero", 500),
        ("generic", "generic", "zero"), ("generic", "generic", "generic"), (500, 500, 500),
    ]
    for modes in profiles:
        heads = tuple(_sensitivity_head(*args, modes, public=public, q29_switch=q29_switch) for args in inputs)
        for v in (F(0), F(1, 10**5)):
            rows = _sensitivity_rows(replay, heads, v)
            print(f"  {modes}, V={v}: {list(map(base._ceil_units, rows))}; "
                  f"{sum(bound <= GATE for bound in rows)}/6 within gate")
    # Final profile above: find adjacent V-grid points at the same row gate.
    cap = _value_headroom(replay, heads)
    if cap is not None:
        bounds = [max(_sensitivity_rows(replay, heads, i * base.UNIT)) for i in (cap, cap + 1)]
        print(f"  C=500 all, V cap {cap} × {base.UNIT}; worst at/next (ceil in 1e-12): "
              f"{list(map(base._ceil_units, bounds))}")
    for label, drift, encoder, early_rounding in (
        ("fixture only", False, False, False),
        ("gain drift without c73 encoder", True, False, False),
        ("gain drift + c73 encoder + generic early alignment rounding", True, True, True),
    ):
        diagnostic = _sensitivity_inputs(replay, clear, budgets, public, drift=drift, encoder=encoder,
                                         early_rounding=early_rounding)
        heads = tuple(_sensitivity_head(*args, (500, 500, 500), public=public, q29_switch=q29_switch)
                      for args in diagnostic)
        worst = max(_sensitivity_rows(replay, heads, F(1, 10**5)))
        print(f"  {label}, C=500 all, V=1/100000, worst ceil in 1e-12: {base._ceil_units(worst)}; "
              f"{'within gate' if worst <= GATE else 'uncertified'}")
    print("Directed early alignment caps at SSA75/89, later C=500 all, V=1/100000 "
          "(zero = no remainder, C=0 retains c0):")
    def alignment_rows(modes):
        return _early_alignment_rows(replay, clear, budgets, public, q29_switch, modes)

    adjacent = base.prior.floor_cap(lambda c: max(alignment_rows((c, 500))), 1, 500, target=GATE)
    for modes in (("zero", "zero"), ("zero", 500), (0, 0), (adjacent, 500), (adjacent + 1, 500), (500, 500)):
        rows = alignment_rows(modes)
        print(f"  {modes}: {list(map(base._ceil_units, rows))} (ceil in 1e-12); "
              f"{sum(row <= GATE for row in rows)}/6 within gate")
    rows = _early_alignment_rows(replay, clear, budgets, public, q29_switch, (500, 500), slotwise=True)
    print(f"  (500, 500), slotwise through SSA138: {list(map(base._ceil_units, rows))} "
          f"(ceil in 1e-12); {sum(row <= GATE for row in rows)}/6 within gate")


def _generated_routed_rows(replay, clear, budgets, public, q29_switch):
    generated = routed.generated_head_radii(replay)
    noise = EarlyNoise(F(5, 10**6), F(1, 10**5), 500, None)
    per_switch, worst_global = (
        _early_alignment_rows(replay, clear, budgets, public, q29_switch, (500, 500),
                              slotwise=True, noise=noise, routed82=radii)
        for radii in (generated.per_switch, generated.worst_global)
    )
    base.prior.require(all(local <= global_ for local, global_ in zip(per_switch, worst_global, strict=True)),
                       "generated per-switch row bound exceeds worst-global control")
    return per_switch, worst_global


def _score_sensitivity_rows(clear):
    from examples.benchmarks import openfhe_q54_execution_error_score as score

    replay = base.generated_replay()
    public = parameters.public_profile()
    budgets = tuple(_coupled_head(head, i, public=public)["joint"] for i, head in enumerate(clear))
    # Use the same fixed-cap Q32 conditional arm in all comparisons.
    cap = score.CENTERED_CAP * Q
    point = routed._point_radii(cap, cap, routed._digit_cap(public), public.scale(32))
    radii = tuple(routed._fold_radii((point,) * len(switches), switches, routed.PERIOD)
                  for _, switches in routed._heads(replay))
    q29_switch = _q29_switch_l2(public, (27, 2))
    print(f"Conditional slotwise rows, Q32 C={score.CENTERED_CAP}, existing downstream caps and V=1e-5. "
          "Replacement arms still omit SSA62–68 drops, encoding, drift and key noise.")
    for label, e54, e68, mode in (
        ("old independent cuts", score.E54, score.E68, None),
        ("coupled score only", F(0), F(0), False),
        ("coupled score + Q36 switches", F(0), F(0), True),
    ):
        noise = EarlyNoise(e54, e68, 500, None)
        rows = _early_alignment_rows(replay, clear, budgets, public, q29_switch, (500, 500), slotwise=True,
                                     noise=noise, routed82=radii, score_switches=mode)
        print(f"  {label}: {list(map(base._ceil_units, rows))} (ceil in 1e-12); "
              f"{sum(row <= GATE for row in rows)}/6 within gate")


def _remaining_noise(replay, clear, budgets, public, q29_switch):
    print("Generated SSA69–101 remaining noise: conditional e54=5e-6, e68=1e-5, V=1e-5, "
          "five existing centered C=500 caps, generic new drops except stated C73.")
    print("Seven physical Q32 +4 switches; 12 uses after partial sums at SSA82. "
          "Uniform caps are sensitivity only: the unsigned P-lift bias is root dependent. "
          "Zero is an omission control.")
    for c73, rotation in ((500, F(0)), (500, F(1, 20_000)), (500, F(1, 10_000)), (500, F(3, 20_000)),
                          (500, "generic"), ("generic", F(1, 20_000))):
        noise = EarlyNoise(F(5, 10**6), F(1, 10**5), c73, rotation)
        rows = _early_alignment_rows(replay, clear, budgets, public, q29_switch, (500, 500),
                                     slotwise=True, noise=noise)
        print(f"  C73={c73}, per-switch sup={rotation}: {list(map(base._ceil_units, rows))} "
              f"(ceil in 1e-12); {sum(row <= GATE for row in rows)}/6 within gate")
    # Round the reported upper endpoint of the earlier unselected stream
    # upward to a common integer cap for both centered P tails.
    upper_cap = _up(2034002634697513673, Q)
    point = routed._point_radii(upper_cap * Q, upper_cap * Q, routed._digit_cap(public), public.scale(32))
    conservative = tuple(routed._fold_radii((point,) * len(switches), switches, routed.PERIOD)
                         for _, switches in routed._heads(replay))
    for cap, radii in ((routed.CENTERED_CAP, routed.head_radii(replay)), (upper_cap, conservative)):
        noise = EarlyNoise(F(5, 10**6), F(1, 10**5), 500, None)
        rows = _early_alignment_rows(replay, clear, budgets, public, q29_switch, (500, 500),
                                     slotwise=True, noise=noise, routed82=radii)
        print(f"  C73=500, routed common B/A cap={cap}, sensitivity only: "
              f"{list(map(base._ceil_units, rows))} (ceil in 1e-12); {sum(row <= GATE for row in rows)}/6 within gate")
    print("The earlier unselected stream had 34/84 misses at the 1600 cap.")
    generated_rows = _generated_routed_rows(replay, clear, budgets, public, q29_switch)
    for label, rows in zip(("per-switch", "worst-global B/A"), generated_rows, strict=True):
        print(f"  C73=500, generated routed Q32 {label}: {list(map(base._ceil_units, rows))} "
              f"(ceil in 1e-12); {sum(row <= GATE for row in rows)}/6 within gate")
    print("Input radii, centered caps, rotation-noise caps, and shared execution assumptions "
          "require independent live evidence. A generic bound above gate leaves that profile uncertified.")


def _existing_generic_rows(replay, budgets):
    """Existing conservative model with exact V and the same W inputs."""
    radii = dict.fromkeys(base.cut_sites(replay), 0)
    for head, budget in zip(replay.heads, budgets, strict=True):
        point, total = F(budget.point, Q), F(8 * budget.mean, Q)
        radii[head.phase, head.index, 103, head.cut_digests[1]] = point
        radii[head.phase, head.index, 125, head.cut_digests[2]] = base._reciprocal_radius(
            head, point, 0, window_radius=total)
    return base.conditional_rows(replay, radii)


def main():
    start = perf_counter()
    clear = _clear_heads()
    print(f"Verified generated clear replay: {perf_counter() - start:.2f}s.")
    print(f"Generated synthetic only: six heads × four directed transforms at N={base.N} per arm.")
    print(f"Effective targets: point W <= {POINT_TARGET}, eight-route mean <= {MEAN_TARGET}.")
    print(f"Legacy synthetic arms outside drift profile: gain94 = {GAIN94}, "
          f"|gain94 - 1| = {float(abs(GAIN94 - 1)):.4g} > {float(base.DRIFT):.4g}.")
    for arm in ("sparse", "single", "cluster"):
        start = perf_counter()
        heads = [_generated_head(head, ordinal, arm) for ordinal, head in enumerate(clear)]
        print(f"{arm}: {perf_counter() - start:.2f}s")
        for secret in SECRETS:
            summaries = [metrics[secret] for metrics in heads]
            worst = [max(getattr(b, field) for b in summaries) for field in Budget.__dataclass_fields__]
            rounded = [_up(value * 10**9, Q) for value in worst]
            point, mean = worst[:2]
            label = "primary" if secret == 4096 else "conditional"
            print(f"  S={secret} ({label}); point/mean, separate point/mean, active/inactive, e75² "
                  f"(ceil in 1e-9): {rounded}; upper bounds within targets: "
                  f"{point <= POINT_TARGET * Q}/{mean <= MEAN_TARGET * Q}")
    print("Omitted: " + "; ".join(OMITTED))
    print(f"Synthetic unit-gain arms, S={SECRET}: local point SSA103 and eight-route mean SSA110/8; gate {GATE}.")
    print("An upper bound above the gate is uncertified, not a proven failure; the full budget remains uncertified.")
    replay = base.generated_replay()
    suffix_bounds = []
    joint_budgets = []
    for ordinal, (head, audited) in enumerate(zip(clear, replay.heads, strict=True)):
        metrics = _coupled_head(head, ordinal)
        for arm, budget in metrics.items():
            bounds = [F(value, Q) for value in (budget.point, budget.mean, budget.inactive_point,
                                               budget.inactive_mean, budget.numerator, budget.factor, budget.cross)]
            status = ["within gate" if value <= GATE else "uncertified" for value in bounds[:2]]
            print(f"  prefix={head.phase.prefix} head={head.index} {arm}: "
                  f"point/mean {status}; point/mean, inactive point/mean, numerator/factor/cross "
                  f"(ceil in 1e-12): {[_up(v.numerator * 10**12, v.denominator) for v in bounds]}")
        joint_budgets.append(metrics["joint"])
        suffix_bounds.append(_suffix_radii(head, audited, metrics["joint"]))
    print("Conditional rows, exact V: existing generic (includes modeled downstream charges), "
          "matched ideal generic, and matched ideal coupled (both omit those charges).")
    for row, (existing, matched) in enumerate(zip(_existing_generic_rows(replay, joint_budgets),
                                                  _suffix_rows(replay, suffix_bounds), strict=True)):
        bounds = (existing, *matched)
        print(f"  row={row}: {[base._ceil_units(bound) for bound in bounds]} (ceil in 1e-12); "
              f"{['within gate' if bound <= GATE else 'uncertified' for bound in bounds]}")
    coupled = tuple(bound for _, bound in suffix_bounds)
    print("Conditional charged coupled rows, assuming shared projection and skip noise contracts: "
          "ideal, added projection, added skip, total (ceil in 1e-12).")
    for row, charged in enumerate(_charged_rows(replay, coupled)):
        costs = charged.ideal, charged.projection_charge, charged.skip_charge, charged.total
        print(f"  row={row}: {list(map(base._ceil_units, costs))}; "
              f"{'within gate' if charged.total <= GATE else 'uncertified'}")
    headroom = _charged_headroom(replay, coupled)
    if headroom is None:
        print("Uniform additional SSA138 radius: charged upper bound already above gate.")
    else:
        at = max(row.total for row in _charged_rows(replay, coupled, headroom * base.UNIT))
        after = max(row.total for row in _charged_rows(replay, coupled, (headroom + 1) * base.UNIT))
        print(f"Uniform additional SSA138 radius: {headroom} units of {base.UNIT}; "
              f"worst bound at/next (ceil in 1e-12): {list(map(base._ceil_units, (at, after)))}.")
    print("Ideal unit-gain omissions: " + "; ".join(COUPLED_OMITTED))
    print(f"Scale floor mismatch: synthetic a27={int(SCALES[27])} (floor), shared D={base.D}.")
    print("Charged comparison adds only modeled projection and independent skip costs. "
          "It does not establish shared scale predicates for the synthetic schedule or cover "
          "remaining suffix noise and interactions; additional radius is an allowance, not an error estimate.")
    public = parameters.public_profile()
    pinned = tuple(_coupled_head(head, i, public=public)["joint"] for i, head in enumerate(clear))
    _sensitivity(replay, clear, pinned, public=public, q29_digits=(27, 2))
    _remaining_noise(replay, clear, pinned, public, _q29_switch_l2(public, (27, 2)))
    print("Pinned residues are generated independently; suffix contracts retain the shared 2e-12 allowance. "
          "Execution scales, Q29 key layout and noise, centered wrap across raw, alignment and dropped "
          "intermediates, linked residues, and input/rounding/switch noise caps remain unqualified.")
    print("Live refusal: " + "; ".join(base.MISSING_EXECUTION_EVIDENCE))


if __name__ == "__main__":
    main()
