"""Synthetic SSA75/94 rescale contributions to point W and its eight-route mean.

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
"""

from dataclasses import dataclass
from fractions import Fraction as F
from hashlib import sha256
from struct import unpack_from
import sys
from time import perf_counter

import numpy as np

from examples.benchmarks import openfhe_q54_execution_error as base
from examples.benchmarks import openfhe_q54_execution_error_reciprocal as reciprocal
from examples.benchmarks import openfhe_q54_execution_error_residual as residual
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

OMITTED = (
    "SSA75 via SSA76–93 into SSA102 (and all cross terms with perturbed SSA102)",
    "ciphertext input/encoding, other rescale and key-switch terms, standalone nominal scale drift",
    "SSA101 scalar encoding/rescale, SSA103 alignment/relinearization/rescale, route switch noise",
    "subsequent reciprocal, value, projection, skip and residual-row propagation",
)


@dataclass(frozen=True)
class ClearHead:
    phase: base.Phase
    index: int
    x75: bytes
    x102: bytes


def _clear_heads():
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
        base.prior.require(tuple(levels[i] for i in (73, 74, 75, 94, 101, 102, 103)) == (34, 33, 32, 31, 30, 28, 27),
                           "generated window levels differ")
        records = local["records"]
        def op(i):
            return unpack_from("<HHH", records[i - 3])

        base.prior.require(tuple(op(i) for i in (75, 94, 101, 102, 103)) ==
                           ((1, 73, 74), (1, 75, 75), (3, 100, 0), (1, 93, 93), (1, 101, 102))
                           and all(op(i) == (0, i - 1, i - 1) for i in range(95, 101)),
                           "generated numerator/weight flow differs")
        offsets = {103: (0,)}
        for ssa in range(104, 111):
            opcode, left, rhs = op(ssa)
            base.prior.require(opcode in (0, 5), "generated W route opcode differs")
            offsets[ssa] = offsets[left] + offsets[rhs] if opcode == 0 else tuple(x + rhs for x in offsets[left])
        base.prior.require(tuple(sorted(offsets[110])) == ROUTES
                           and len(reciprocal._window_switches(reference)) == 7, "generated W routes differ")
        x75, x102 = (np.asarray(local["values"][i], dtype="<f8", order="C").tobytes() for i in (75, 102))
        base.prior.require(sha256(x102).hexdigest() == reference.input_cuts[2].digest,
                           "generated SSA102 clear endpoint digest differs")
        captured.append(ClearHead(reference.phase, reference.index, x75, x102))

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


def main():
    start = perf_counter()
    clear = _clear_heads()
    print(f"Verified generated clear replay: {perf_counter() - start:.2f}s.")
    print(f"Generated synthetic only: six heads × four directed transforms at N={base.N} per arm.")
    print(f"Effective targets: point W <= {POINT_TARGET}, eight-route mean <= {MEAN_TARGET}.")
    print(f"Synthetic gain94 = {GAIN94}; no live qualification.")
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


if __name__ == "__main__":
    main()
