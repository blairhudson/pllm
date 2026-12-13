"""Conditional no-wrap sweep for generated Q54 attention SSA69–138.

Assume the three input radii, the public FLEXIBLEAUTO scale/basis profile,
HYBRID switch/key noise bounds, an all-root secret cap of 4096, and the
encoder/rounding bounds. For the decrypted ring polynomial, inverse odd-root
embedding bounds each coefficient by the all-root complex sup (the inverse
weights have modulus 1/N). The generated real clear intervals cover every
packed lane, hence also the conjugates. Strictly below Q/2 gives a unique
centered representative. This says nothing about individual ciphertext
components, encrypted execution, or accuracy on residual rows.
"""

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


U = base.upstream
require = base.prior.require
INPUTS = ((54, 36), (68, 34), (2, 24))
ALIGNMENTS = ((75, 73, 34, 33), (89, 85, 32, 31), (103, 101, 30, 28),
              (117, 113, 27, 26), (126, 103, 27, 24), (138, 125, 23, 22))
ROTATIONS = (76, 78, 79, 81, 104, 106, 107, 109, 127, 129, 130, 132)
LONG_ROTATIONS = (81, 109, 132)
ROUND = F(base.N * (1 + base.S), 2)


def _extent(box):
    require(all(v.shape == (U.SLOTS,) and np.isfinite(v).all()
                and np.array_equal(*np.split(v, 2)) for v in box)
            and len(box) == 2 and np.all(box[0] <= box[1]),
            "invalid directed all-lane clear extent")
    return max(float(np.max(np.abs(v))) for v in box)


@cache
def _clear_heads():
    """Capture immutable caps at the pinned directed replay's actual head exits."""
    replay = base.generated_replay()
    staged, binding, skip = U._generated_composition_operands()
    candidate = U._checked_generated_candidate(staged, binding, skip)
    heads = []

    def capture(frame, event, result):
        if event != "return" or frame.f_code is not U._program.__code__:
            return
        local = frame.f_locals
        if local["prefix"] is None:
            return
        head = replay.heads[len(heads)]
        program = local["data"]
        caller = frame.f_back
        require(caller is not None and caller.f_code is U._replay_candidate.__code__
                and caller.f_locals["head"] == head.index and caller.f_locals["resident_prefix"] == head.phase.prefix
                and (local["prefix"], local["rows"]) == (head.phase.prefix, head.phase.active_rows)
                and sha256(program).hexdigest() == head.phase.program
                and result[0] is local["values"][138], "generated wrap head binding differs")
        U._check_delayed_value_order(program, local["execution_order"])
        require(base._value_switches(program, tuple(local["value_schedule"].values()))
                == tuple(s for s in head.switches if s.stage == "Attention"),
                "generated wrap value switches differ")
        require(base._reciprocal_ops(local, lambda ssa: F(_extent(local["values"][ssa]))) == head.reciprocal,
                "generated wrap reciprocal schedule differs")
        values = local["values"]
        require(tuple(sha256(np.asarray(values[i], dtype="<f8", order="C").tobytes()).hexdigest()
                      for i in base.CUTS) == head.cut_digests, "generated wrap cut digests differ")
        sites = (2, 54, 68, *range(69, 139))
        caps = tuple((i, _extent(values[i])) for i in sites)
        heads.append((head.phase.prefix, head.index, program, tuple(local["levels"]), caps))

    previous = sys.getprofile()
    sys.setprofile(capture)
    try:
        report, _ = U._replay_candidate(staged, binding, candidate.wire, candidate, fourfold=True, delayed_value=True)
    finally:
        sys.setprofile(previous)
    require(report["status"] == "deterministic-slack" and report["sha256"] == base.prior.CLEAR_WIRE
            and tuple((p, h) for p, h, *_ in heads) == tuple((p, h) for p in (4, 5, 6) for h in (0, 1)),
            "generated wrap head coverage differs")
    return tuple(heads)


@dataclass(frozen=True)
class Check:
    ssa: int
    state: str
    towers: int
    headroom: int | None


class WrapRefusal(ValueError):
    def __init__(self, prefix, head, check):
        self.prefix = prefix
        self.head = head
        self.check = check
        super().__init__(f"prefix {prefix} head {head} SSA{check.ssa} {check.state} Q{check.towers}: "
                         "strict centered wrap bound not established")


def _headroom(modulus, twice_extent):
    """Exact floor log2(Q/(2*extent)) after a successful strict check."""
    ratio = F(modulus) / twice_extent
    n, d = ratio.as_integer_ratio()
    bits = n.bit_length() - d.bit_length()
    return bits - (n < d << bits)


def _strict_check(prefix, head, ssa, state, level, modulus, scale, clear, error):
    extent = 2 * scale * (clear + error)
    if extent >= modulus:
        raise WrapRefusal(prefix, head, Check(ssa, state, level, None))
    return Check(ssa, state, level, _headroom(modulus, extent) if extent else None)


def _switch_numerator(q, p):
    digits = tuple(q[i:i + 27] for i in range(0, len(q), 27))
    gadget = F(39 * base.N**2 * sum(len(digit) * prod(digit) for digit in digits), prod(p))
    return 20 * base.N * (1 + base.S) + gadget


def _up(radius):
    return base.UNIT * base._ceil_units(radius)


def _after_drop(clear, error, drift, scale):
    return _up((1 + drift) * error + abs(drift) * clear + ROUND / scale)


def _align(ssa, clear, error, source, target, public, check):
    h = public.scalar(source, target)
    scale = h * public.scale(source)
    for n in range(source, target, -1):
        check(ssa, "alignment-scaled", n, scale, clear, error)
    error = _after_drop(clear, error, public.alignment_drift(source, target, h), public.scale(target))
    check(ssa, "alignment-drop", target, public.scale(target), clear, error)
    return error


def _coverage(records, trace):
    """Require coverage independently of the propagation branches."""
    expected = {(i, "input") for i, _ in INPUTS}
    for i, record in enumerate(records[66:136], 69):
        op = unpack_from("<H", record)[0]
        expected.add((i, "output"))
        if op == 5:
            for j in range(4 if i in LONG_ROTATIONS else 1):
                expected.update(((i, f"pre-rotate-{j}"), (i, f"post-rotate-{j}")))
        if op == 1:
            expected.update(((i, "pre-relin"), (i, "post-relin")))
        if op == 3:
            expected.add((i, "plaintext-product"))
        if (op in (1, 3) and i != 126) or i == 133:
            expected.add((i, "pre-drop"))
    observed = {(c.ssa, c.state) for c in trace}
    alignment_levels = {(i, n) for i, _, source, target in ALIGNMENTS for n in range(target + 1, source + 1)}
    require({(c.ssa, c.towers) for c in trace if c.state == "alignment-scaled"} == alignment_levels
            and {(c.ssa, c.towers) for c in trace if c.state == "alignment-drop"}
            == {(i, target) for i, _, _, target in ALIGNMENTS}
            and observed - {(i, state) for i, *_ in ALIGNMENTS for state in ("alignment-scaled", "alignment-drop")}
            == expected
            and len(trace) == len(expected) + len(alignment_levels) + len(ALIGNMENTS),
            "generated wrap trace is missing a state or checks one twice")


def _run_head(head, radii, public):
    prefix, index, program, levels, caps = head
    records = U._audit_packed_wire(program, "Q54 conditional wrap")
    delayed = U._check_delayed_value_schedule(program, U._delayed_value_schedule(program))
    q, p = (tuple(pair[0] for pair in basis) for basis in (public.q, public.p))
    moduli = {n: prod(q[:n]) for n in range(21, 37)}
    scales = {n: public.scale(n) for n in moduli}
    switch = {n: _switch_numerator(q[:n], p) for n in moduli}
    clear = {i: F(value) for i, value in caps}
    trace = []

    def check(ssa, state, level, scale, c, e):
        trace.append(_strict_check(prefix, index, ssa, state, level, moduli[level], scale, c, e))

    require(all(levels[i] == n for i, n in INPUTS), "generated wrap input levels differ")
    errors = {}
    for (i, n), radius in zip(INPUTS, radii, strict=True):
        errors[i] = radius
        check(i, "input", n, scales[n], clear[i], radius)
    alignments = {i: (operand, source, target) for i, operand, source, target in ALIGNMENTS}
    require(tuple(i for i in range(69, 139) if unpack_from("<H", records[i - 3])[0] == 5) == ROTATIONS,
            "generated wrap rotation sites differ")
    for i in range(69, 139):
        op, left, rhs = unpack_from("<HHH", records[i - 3])
        level = levels[i]
        a = errors[left]
        if op == 5:
            steps = U.ROTATION_CHAINS.get(rhs, (rhs,)) if i not in delayed else delayed[i].rotations
            require(steps == (4,) * (4 if i in LONG_ROTATIONS else 1) and sum(steps) == rhs
                    and level == levels[left], "generated wrap physical rotation differs")
            scale = scales[level] ** (2 if i in delayed else 1)
            for j, _ in enumerate(steps):
                check(i, f"pre-rotate-{j}", level, scale, clear[left], a)
                a = _up(a + switch[level] / scale)
                check(i, f"post-rotate-{j}", level, scale, clear[left], a)
            check(i, "output", level, scale, clear[i], a)
            errors[i] = a
            continue
        if op in (1, 3):
            n = levels[left] if op == 3 else min(levels[left], levels[rhs])
            require(level == n - (i != 126), "generated wrap product drop differs")
            scale = scales[n] ** 2
            if op == 1:
                b = errors[rhs]
                if levels[left] != levels[rhs]:
                    operand, source, target = alignments[i]
                    require(operand in (left, rhs) and levels[operand] == source and target == n,
                            "generated wrap alignment operands differ")
                    if operand == left:
                        a = _align(i, clear[left], a, source, target, public, check)
                    else:
                        b = _align(i, clear[rhs], b, source, target, public, check)
                else:
                    require(i not in alignments, "generated wrap alignment missing")
                e = _up(base._product(clear[left], a, clear[rhs], b))
                check(i, "pre-relin", n, scale, clear[i], e)
                e = _up(e + switch[n] / scale)
                check(i, "post-relin", n, scale, clear[i], e)
            else:
                lanes = np.frombuffer(records[i - 3], "<f8", offset=6)
                require(lanes.size and np.isfinite(lanes).all() and np.all(lanes == lanes[0]),
                        "generated wrap plaintext multiplier differs by lane")
                coefficient = abs(F(float(lanes[0])))
                e = _up(base._product(clear[left], a, coefficient, base.E))
                check(i, "plaintext-product", n, scale, clear[i], e)
        elif op == 0:
            n = levels[left]
            require(level == n - (i == 133) and levels[rhs] == n, "generated wrap sum/drop levels differ")
            scale = scales[n] ** (2 if i in delayed else 1)
            e = _up(a + errors[rhs])
        else:
            require(op in (2, 4) and level == levels[left], "generated wrap unary operation differs")
            n, scale = level, scales[level]
            e = _up(a + (base.E if op == 2 else 0))
        if n != level:
            check(i, "pre-drop", n, scale, clear[i], e)
            scale = scales[level]
            e = _after_drop(clear[i], e, public.product_drift(n), scale)
        check(i, "output", level, scale, clear[i], e)
        errors[i] = e
    _coverage(records, trace)
    return tuple(trace)


def sweep(input_radius):
    """Check six generated heads at a common exact complex-sup input radius."""
    radius = base._snapshot_radius(input_radius, "expected exact nonnegative conditional input radius")
    public = parameters.public_profile()
    parameters.check_profile(public)
    return tuple((*item[:2], _run_head(item, (radius,) * 3, public)) for item in _clear_heads())


def main():
    for radius in (F(0), F(1, 1000), F(1, 100), F(1)):
        try:
            result = sweep(radius)
        except WrapRefusal as error:
            print(f"radius {radius}: refused: {error}")
            continue
        entries = [(c.headroom, p, h, c) for p, h, trace in result for c in trace if c.headroom is not None]
        bits, prefix, head, check = min(entries, key=lambda item: item[0])
        print(f"radius {radius}: {sum(len(t) for _, _, t in result)} checks; at least {bits} bits "
              f"at prefix {prefix} head {head} SSA{check.ssa} {check.state} Q{check.towers}")
    print("Generated conditional no-wrap only; no encrypted execution or accuracy claim.")


if __name__ == "__main__":
    main()
