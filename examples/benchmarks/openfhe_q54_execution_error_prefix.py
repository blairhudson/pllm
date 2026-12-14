"""Directed CPU sensitivity from generated Q/K inputs to the SSA54 cut.

The two arms use identical packed bytes. Radii are complex disks on the
full OpenFHE slot orbit (the other half follows by conjugacy). In the C
sweep each physical rotation assumes |centered P-tail| <= C for both
components, and each last-limb drop assumes |centered normalized remainder|
<= C for both components. The relin tail retains the generic unsigned
bound. The uniform incoming radii start at the already-packed Q/K operands.
Neither the C nor incoming bounds are established by a ciphertext sample.
"""

import argparse
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F
from functools import cache
from hashlib import sha256
from math import prod
from struct import unpack_from
import sys

import numpy as np

from examples.benchmarks import openfhe_q54_execution_error as base
from examples.benchmarks import openfhe_q54_execution_error_parameters as parameters
from examples.benchmarks import openfhe_q54_execution_error_routed as routed
from examples.benchmarks import openfhe_q54_execution_error_wrap as wrap
from examples.benchmarks import openfhe_q54_measurement as measurement


U = base.upstream
require = base.prior.require
ORBIT, PERIOD = base.N // 2, U.SLOTS
GATE = F(5, 10**6)
OMITTED = (
    "Proof or measurement of incoming all-root Q/K radii, matching secret/key caps, encoder and centered-tail caps",
    "No-wrap before entry, key generation and implementation fidelity, and individual ciphertext-component bounds",
    "SSA55 onward, downstream coupling/row error, Decode, native execution and allocation fit",
)


@dataclass(frozen=True)
class ClearHead:
    prefix: int
    index: int
    program: bytes
    endpoints: tuple[bytes, ...]  # SSA0..54, excluding resident V (SSA2).
    levels: tuple[int, ...]
    active: bytes


@cache
def _clear_heads():
    base._check_source(base._PROVIDER.read_text())
    staged, binding, skip = U._generated_composition_operands()
    candidate = U._checked_generated_candidate(staged, binding, skip)
    U._split_generated_candidate(candidate)
    heads = []

    def capture(frame, event, result):
        if event != "return" or frame.f_code is not U._program.__code__:
            return
        local = frame.f_locals
        if local["prefix"] is None:
            return
        phase, index = divmod(len(heads), 2)
        rows, prefix = U.TWO_DECODE_SHAPES[phase]
        caller = frame.f_back
        program = local["data"]
        require(caller is not None and caller.f_code is U._replay_candidate.__code__
                and caller.f_locals["head"] == index and caller.f_locals["resident_prefix"] == prefix
                and (local["rows"], local["prefix"]) == (rows, prefix)
                and program == measurement._attention_program(phase)
                and result[0] is local["values"][138], "generated prefix head binding differs")
        U._check_delayed_value_order(program, local["execution_order"])
        indices = dict(zip((0, 1, 2, *local["execution_order"]), range(139), strict=True))
        endpoints = tuple(b"" if ssa == 2 else _snapshot(local["values"][indices[ssa]]) for ssa in range(55))
        levels = tuple(local["levels"][indices[ssa]] for ssa in range(55))
        active = local["active"]
        for ssa in (25, 54):
            require(not _box(endpoints[ssa])[:, ~active].any(), "generated padding is not clear zero")
        heads.append(ClearHead(prefix, index, program, endpoints, levels, active.tobytes()))

    previous = sys.getprofile()
    sys.setprofile(capture)
    try:
        report, _ = U._replay_candidate(staged, binding, candidate.wire, candidate, fourfold=True, delayed_value=True)
    finally:
        sys.setprofile(previous)
    require(report["status"] == "deterministic-slack" and report["sha256"] == base.prior.CLEAR_WIRE
            and tuple((h.prefix, h.index) for h in heads) == tuple((p, i) for p in (4, 5, 6) for i in range(2)),
            "generated prefix replay coverage differs")
    return tuple(heads)


def _snapshot(box):
    wrap._extent(box)
    return np.asarray(box, dtype="<f8", order="C").tobytes()


def _box(data):
    return np.frombuffer(data, "<f8").reshape(2, PERIOD)


def _up(value):
    return np.nextafter(value, np.inf, where=value != 0, out=np.zeros_like(value))


def _bound(value):
    return U._outward_float(F(value), 1)


def _sum(a, b):
    return _up(a + b)


def _mul(a, b):
    value = a * b
    return np.nextafter(value, np.inf, where=(a != 0) & (b != 0), out=np.zeros_like(value))


def _product(x, a, y, b):
    return _sum(_sum(_mul(x, b), _mul(y, a)), _mul(a, b))


def _drift(clear, error, gain, additive):
    return _sum(_sum(_mul(_bound(1 + gain), error), _mul(_bound(abs(gain)), clear)), additive)


def _roll(values, offset):
    return np.roll(values, -offset)


def _routes(graph, rotations, delayed):
    """A route key names one injection and one physical source slot offset."""
    routes = {3: Counter({((3, 0), 0): 1})}
    for ssa in range(4, 24):
        op, left, rhs = graph[ssa]
        row = routes[left]
        if op == 5:
            for j, offset in enumerate(rotations[ssa]):
                row = Counter({(site, (shift + offset) % ORBIT): n for (site, shift), n in row.items()})
                row[(ssa, j), 0] += 1
        elif op == 0:
            row = row + routes[rhs]
        else:
            raise ValueError("unexpected score reduction opcode")
        routes[ssa] = row
        if delayed and ssa in measurement.SCORE_DROPS_AFTER:
            target = measurement.SCORE_DROPS_AFTER[ssa]
            routes[target] = routes[target] + Counter({((target, -1), 0): 1})
    return routes[16], routes[23]


def _route_sum(left, right, sources, mask):
    """Combine repeated uses of the same complex error before taking abs."""
    # Cache exact signed coefficient magnitudes for each distinct count pair
    # and binary64 mask word; float rounding must not shrink cancellation.
    weights, inv = np.unique(mask, return_inverse=True)
    right_sum = np.zeros(ORBIT)
    centered = np.zeros(ORBIT)
    coefficients = {}
    for route in dict.fromkeys((*left, *right)):
        a, b = left[route], right[route]
        key = a, b
        if key not in coefficients:
            coefficients[key] = np.asarray([_bound(abs(a + b * F(float(w)))) for w in weights])[inv]
        site, shift = route
        radius = _roll(sources[site], shift)
        centered = _sum(centered, _mul(coefficients[key], radius))
        if b:
            right_sum = _sum(right_sum, _mul(b, radius))
    return centered, right_sum


@dataclass(frozen=True)
class Charges:
    scales: dict
    moduli: dict
    rounds: dict
    relin: dict
    rotation: np.ndarray


def _charges(cap, delayed):
    # Rebuild mutable charge data for each consumer. Public basis/scale
    # words and routed bias radii are immutable; no arrays or Fractions are shared.
    public = parameters.public_profile()
    q, p = (tuple(pair[0] for pair in basis) for basis in (public.q, public.p))
    scales = {n: public.scale(n) for n in range(36, 44)}
    moduli = {n: prod(q[:n]) for n in scales}
    remainder = wrap.ROUND if cap is None else (1 + base.S) * cap
    rounds = {n: _bound(remainder / scale) for n, scale in scales.items()}
    relin = {n: _bound(wrap._switch_numerator(q[:n], p) / (q[n - 1] * scales[n - 1]))
             for n in range(37, 44)}
    towers = 43 if delayed else 42
    divisor = q[42] * scales[42] if delayed else scales[42]
    numerator = wrap._switch_numerator(q[:towers], p)
    if cap is None:
        rotation = np.full(ORBIT, _bound(numerator / divisor))
    else:
        # Replace only the generic P-tail charge with directed unsigned bias
        # and the assumed centered B/A cap. The digit term remains unchanged.
        digit = numerator - 20 * base.N * (1 + base.S)
        bias = np.asarray(routed._bias_radii())
        points = {int(b): _bound((digit + (1 + base.S) * (cap + int(b))) / divisor) for b in np.unique(bias)}
        rotation = np.asarray([points[b] for b in bias])
    return Charges(scales, moduli, rounds, relin, rotation)


@dataclass(frozen=True)
class HeadRadius:
    prefix: int
    head: int
    packed_sha256: str
    radii54: bytes
    active_max: float
    padding_max: float
    min_wrap_bits: int

    def slots(self):
        """Read-only full physical orbit, including clear-zero padding."""
        return np.frombuffer(self.radii54, "<f8")


def _head_radius(head, cap, delayed, query, key):
    public = parameters.public_profile()
    charges = _charges(cap, delayed)
    phase = head.prefix - 4
    records = U._audit_packed_wire(head.program, "Q54 score prefix")
    order = U._DELAYED_VALUE_ORDER
    graph = {ssa: unpack_from("<HHH", record) for ssa, record in enumerate(records, 3)}
    raw_states, drop_states, _ = measurement._score_schedule(graph, order)
    rotations = dict(measurement.SCORE_ROTATIONS)
    trace = tuple(measurement.attention_boundaries(phase, head.index, delayed_score=delayed))
    by_site = {b.site: b for b in trace}
    site = measurement.Site
    levels = head.levels
    require(ORBIT % PERIOD == 0 and levels[:3] == measurement.ENTRY and levels[54] == 36
            and [ssa for ssa in order if 24 <= ssa <= 54] == [*range(24, 34), 46, 47, *range(34, 46), *range(48, 55)],
            "generated prefix order or levels differ")
    magnitudes = {i: np.tile(np.max(np.abs(_box(data)), axis=0), ORBIT // PERIOD)
                  for i, data in enumerate(head.endpoints) if data}
    wrap_bits = []

    def check(ssa, state, n, scale, clear, error):
        extent = float(np.max(error))
        if not np.isfinite(extent):
            raise wrap.WrapRefusal(head.prefix, head.index, wrap.Check(ssa, state, n, None))
        bound = wrap._strict_check(head.prefix, head.index, ssa, state, n, charges.moduli[n], scale,
                                   F(float(np.max(clear))), F(extent))
        if bound.headroom is not None:
            wrap_bits.append(bound.headroom)

    def drop(ssa, n, clear, error, local_noise):
        check(ssa, "pre-drop", n, charges.scales[n]**2, clear, error)
        return _drift(clear, error, public.product_drift(n), local_noise)

    def align(ssa, operand, target, error):
        source = levels[operand]
        if source == target:
            return error
        word = public.scalar(source, target)
        gain = public.alignment_drift(source, target, word)
        clear = magnitudes[operand]
        scaled = word * charges.scales[source]
        for n in range(source, target, -1):
            check(ssa, "alignment-scaled", n, scaled, clear, error)
        error = _drift(clear, error, gain, charges.rounds[target])
        check(ssa, "alignment-drop", target, charges.scales[target], clear, error)
        return error

    def coefficient(ssa):
        coeff = np.frombuffer(records[ssa - 3], "<f8", offset=6)
        require(coeff.size == PERIOD and np.isfinite(coeff).all(), "invalid score prefix coefficient")
        return np.tile(coeff, ORBIT // PERIOD)

    check(0, "input", 43, charges.scales[43], magnitudes[0], query)
    check(1, "input", 43, charges.scales[43], magnitudes[1], key)
    with np.errstate(over="ignore"):
        product = _product(magnitudes[0], query, magnitudes[1], key)
    scale = charges.scales[43]**2
    check(3, "pre-relin", 43, scale, magnitudes[3], product)
    # For wrap checks use a raw numerator bound. Routed errors are normalized
    # to the final Q42 scale, including the delayed arm's eventual division.
    raw_switch = _mul(charges.relin[43], _bound(1 / (1 + public.product_drift(43))))
    check(3, "post-relin", 43, scale, magnitudes[3], _sum(product, raw_switch))
    drop3 = charges.relin[43] if delayed else _sum(charges.relin[43], charges.rounds[42])
    product = _drift(magnitudes[3], product, public.product_drift(43), drop3)
    sources = {(3, 0): product}
    sources.update({(ssa, j): charges.rotation for ssa, chain in rotations.items() for j in range(len(chain))})
    if delayed:
        sources.update({(ssa, -1): np.full(ORBIT, charges.rounds[42]) for ssa in (16, 23)})
    left, right = _routes(graph, rotations, delayed)
    mask = coefficient(24)
    centered, mean_radius = _route_sum(left, right, sources, mask)
    # Bound all pre-centering raw values with a separate unsigned replay for
    # strict wrap checks; use the signed shared routes for the emitted radius.
    to_raw = _bound(1 / (1 + public.product_drift(43))) if delayed else 1.
    n = 43 if delayed else 42
    physical_scale = scale if delayed else charges.scales[42]
    prefix_radii = {3: _mul(product, to_raw)}
    check(3, "output", n, physical_scale, magnitudes[3], prefix_radii[3])
    for ssa in range(4, 24):
        op, a, b = graph[ssa]
        e, clear = prefix_radii[a], magnitudes[a]
        if op == 5:
            for j, offset in enumerate(rotations[ssa]):
                boundary = by_site[site(ssa, "rotate", j)]
                require(boundary.score_state == raw_states[ssa] if delayed else
                        dict(boundary.footprint)["basis_switch"] == n * measurement.LIMB_BYTES,
                        "score rotation measurement state differs")
                check(ssa, f"pre-rotate-{j}", n, physical_scale, clear, e)
                clear, e = _roll(clear, offset), _sum(_roll(e, offset), _mul(charges.rotation, to_raw))
                check(ssa, f"post-rotate-{j}", n, physical_scale, clear, e)
        else:
            e = _sum(e, prefix_radii[b])
        prefix_radii[ssa] = e
        check(ssa, "output", n, physical_scale, magnitudes[ssa], e)
    if delayed:
        for ssa in (16, 23):
            require(by_site[site(ssa, "drop")].score_state == drop_states[ssa], "score drop measurement state differs")
            error = _drift(magnitudes[ssa], prefix_radii[ssa], public.product_drift(43), charges.rounds[42])
            check(ssa, "branch-drop", 42, charges.scales[42], magnitudes[ssa], error)

    encoder = _bound(base.E)
    mean_plain = _product(magnitudes[23], mean_radius, np.abs(mask), encoder)
    check(24, "pre-drop", 42, charges.scales[42]**2, magnitudes[24], mean_plain)
    # Shared ideal mask multiplication is already in centered. Only charge
    # the additional encoder, gain drift and the independent mean drop.
    local = _mul(encoder, _sum(magnitudes[23], mean_radius))
    mean_extra = _sum(_sum(local, _mul(_bound(abs(public.product_drift(42))),
                                      _sum(magnitudes[24], mean_plain))), charges.rounds[41])
    mean_out = _drift(magnitudes[24], mean_plain, public.product_drift(42), charges.rounds[41])
    check(24, "output", 41, charges.scales[41], magnitudes[24], mean_out)
    alignment_drift = public.alignment_drift(42, 41, public.scalar(42, 41))
    score16 = prefix_radii[16] if not delayed else _drift(
        magnitudes[16], prefix_radii[16], public.product_drift(43), charges.rounds[42])
    aligned = align(25, 16, 41, score16)
    require(levels[24:26] == (41, 41), "score center measurement levels differ")
    check(25, "output-unsigned", 41, charges.scales[41], magnitudes[25], _sum(aligned, mean_out))
    error = _sum(_sum(centered, mean_extra), _sum(
        _mul(_bound(abs(alignment_drift)), _sum(magnitudes[16], score16)), charges.rounds[41]))
    errors = {25: error}

    for ssa in order:
        if not 26 <= ssa <= 54:
            continue
        op, a, b = graph[ssa]
        n = min(levels[a], levels[b]) if op in (0, 1) else levels[a]
        left_error = align(ssa, a, n, errors[a])
        if op in (0, 1):
            right_error = align(ssa, b, n, errors[b])
            if op == 0:
                error = _sum(left_error, right_error)
            else:
                error = _product(magnitudes[a], left_error, magnitudes[b], right_error)
                check(ssa, "pre-relin", n, charges.scales[n]**2, magnitudes[ssa], error)
                raw = _mul(charges.relin[n], _bound(1 / (1 + public.product_drift(n))))
                error = _sum(error, raw)
        elif op == 3:
            error = _product(magnitudes[a], left_error, np.abs(coefficient(ssa)), encoder)
        elif op == 6:
            coefficient(ssa)
            error = _sum(left_error, encoder)
        else:
            raise ValueError("unexpected score polynomial opcode")
        expected = levels[ssa]
        require(expected == n - (op in (1, 3)) and dict(
            by_site[site(ssa, "drop" if op in (1, 3) else "arithmetic")].owners)[ssa] == expected,
                "score polynomial measurement level differs")
        if op in (1, 3):
            error = drop(ssa, n, magnitudes[ssa], error, charges.rounds[expected])
        check(ssa, "output", expected, charges.scales[expected], magnitudes[ssa], error)
        errors[ssa] = error
    active = np.tile(np.frombuffer(head.active, np.bool_), ORBIT // PERIOD)
    radius = errors[54]
    require(np.isfinite(radius).all(), "nonfinite SSA54 radius")
    return HeadRadius(head.prefix, head.index, sha256(head.program).hexdigest(), radius.astype("<f8").tobytes(),
                      float(np.max(radius[active])), float(np.max(radius[~active])), min(wrap_bits))


def compare(*, centered_cap, query_radius=0, key_radius=0):
    """Return eager and delayed tuples of six head radii; None uses generic tails."""
    if centered_cap is not None:
        centered_cap = base._snapshot_radius(centered_cap, "invalid centered root cap")
        require(centered_cap <= base.N // 2, "invalid centered root cap")
    q, k = (_bound(base._snapshot_radius(r, "invalid incoming Q/K radius")) for r in (query_radius, key_radius))
    heads = _clear_heads()
    return tuple(tuple(_head_radius(h, centered_cap, delayed, q, k) for h in heads) for delayed in (False, True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cap_group = parser.add_mutually_exclusive_group()
    cap_group.add_argument("--cap", type=F, action="append")
    cap_group.add_argument("--generic", action="store_true")
    parser.add_argument("--query-radius", type=F, default=0)
    parser.add_argument("--key-radius", type=F, default=0)
    args = parser.parse_args()
    print("CPU conditional SSA54 radii; secret sup <=4096, key coefficient <=39, encoder radius <=2^-29.")
    print("Omitted:", "; ".join(OMITTED))
    for cap in (None,) if args.generic else args.cap or (500, 200, 100):
        print(f"C={cap}, Q={args.query_radius}, K={args.key_radius}")
        for arm, rows in zip(("eager", "delayed"), compare(centered_cap=cap, query_radius=args.query_radius,
                                                          key_radius=args.key_radius), strict=True):
            for h in rows:
                passed = max(h.active_max, h.padding_max) <= GATE
                print(f"  {arm:7} {h.prefix}/{h.head} {h.packed_sha256[:12]} active={h.active_max:.9g} "
                      f"padding={h.padding_max:.9g} wrap={h.min_wrap_bits} bits e54={'within' if passed else 'exceeds'}")


if __name__ == "__main__":
    main()
