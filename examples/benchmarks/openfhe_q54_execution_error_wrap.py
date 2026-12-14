"""Conditional no-wrap sweeps for generated Q54 attention.

Assume the three input radii, the public FLEXIBLEAUTO scale/basis profile,
HYBRID switch/key noise bounds, an all-root secret cap of 4096, and the
encoder/rounding bounds. For the decrypted ring polynomial, inverse odd-root
embedding bounds each coefficient by the all-root complex sup (the inverse
weights have modulus 1/N). The generated real clear intervals cover every
packed lane, hence also the conjugates. Strictly below Q/2 gives a unique
centered representative. This no-wrap check does not bound individual
ciphertext components or establish encrypted execution.

The prefix starts at repacked Q/K. The integrated comparison generates the
physical SSA54 disks and couples them through score and the Q28 delayed
reciprocal suffix. The loose and independently assumed cuts use the eager
reciprocal suffix for comparison.
"""

from argparse import ArgumentParser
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
from examples.benchmarks import openfhe_q54_execution_error_reciprocal as reciprocal
from examples.benchmarks import openfhe_q54_measurement as measurement


U = base.upstream
require = base.prior.require
INPUTS = ((54, 36), (68, 34), (2, 24))
ALIGNMENTS = ((75, 73, 34, 33), (89, 85, 32, 31), (103, 101, 30, 28),
              (117, 113, 27, 26), (126, 103, 27, 24), (138, 125, 23, 22))
ROTATIONS = (76, 78, 79, 81, 104, 106, 107, 109, 127, 129, 130, 132)
LONG_ROTATIONS = (81, 109, 132)
W_FORK = reciprocal.W_FORK
ROUND = F(base.N * (1 + base.S), 2)
PREFIX_INPUTS = ((0, 43), (1, 43))
PREFIX_ALIGNMENTS = {
    25: (16, 42, 41), 29: (26, 40, 39), 30: (25, 41, 40),
    46: (29, 39, 38), 34: (27, 40, 39), 42: (32, 39, 38),
    48: (47, 38, 37), 52: (51, 37, 36), 68: (64, 36, 35),
}
SCORE_CUTS = (54, 61, 63, 68)
_PREFIX_SCORE_DROPS = ((18, 16), (23, 23))


def _extent(box):
    require(all(v.shape == (U.SLOTS,) and np.isfinite(v).all()
                and np.array_equal(*np.split(v, 2)) for v in box)
            and len(box) == 2 and np.all(box[0] <= box[1]),
            "invalid directed all-lane clear extent")
    return max(float(np.max(np.abs(v))) for v in box)


@dataclass(frozen=True)
class PrefixHead:
    phase: base.Phase
    index: int
    program: bytes
    order: tuple[int, ...]
    levels: tuple[int, ...]
    caps: tuple[F, ...]
    score_digests: tuple[str, ...]
    prefix_digests: tuple[str, ...]


def _digest(box):
    return _wire_digest(np.asarray(box, dtype="<f8", order="C").tobytes())


def _wire_digest(data):
    return sha256(data).hexdigest()


@cache
def _clear_replay():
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
        order = local["execution_order"]
        U._check_delayed_value_order(program, order)
        positions = dict(zip((0, 1, 2, *order), range(139), strict=True))
        require(base._value_switches(program, tuple(local["value_schedule"].values()))
                == tuple(s for s in head.switches if s.stage == "Attention"),
                "generated wrap value switches differ")
        require(base._reciprocal_ops(local, lambda ssa: F(_extent(local["values"][ssa]))) == head.reciprocal,
                "generated wrap reciprocal schedule differs")
        values = local["values"]
        require(tuple(_digest(values[positions[i]]) for i in base.CUTS) == head.cut_digests,
                "generated wrap cut digests differ")
        levels = tuple(local["levels"][positions[i]] for i in range(139))
        sites = (2, 54, 68, *range(69, 139))
        caps = tuple((i, _extent(values[positions[i]])) for i in sites)
        prefix_caps = tuple(F(_extent(values[positions[i]])) for i in range(69))
        prefix = PrefixHead(head.phase, head.index, program, order, levels, prefix_caps,
                            tuple(_digest(values[positions[i]]) for i in SCORE_CUTS),
                            tuple(_digest(values[positions[i]]) if i != 2 else "" for i in range(55)))
        heads.append((prefix, (head.phase.prefix, head.index, program, levels, caps)))

    previous = sys.getprofile()
    sys.setprofile(capture)
    try:
        report, _ = U._replay_candidate(staged, binding, candidate.wire, candidate, fourfold=True, delayed_value=True)
    finally:
        sys.setprofile(previous)
    require(report["status"] == "deterministic-slack" and report["sha256"] == base.prior.CLEAR_WIRE
             and tuple(suffix[:2] for _, suffix in heads) == tuple((p, h) for p in (4, 5, 6) for h in (0, 1)),
            "generated wrap head coverage differs")
    return tuple(heads)


@cache
def _clear_heads():
    return tuple(suffix for _, suffix in _clear_replay())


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


def _suffix_schedule(head, *, q28, delayed_score):
    """Bind the ordered wrap sites and surviving owners to the allocation census."""
    prefix, index, program, levels, _ = head
    phase = prefix - 4
    require(type(q28) is bool and W_FORK == measurement.W_FORK
            and program == measurement._attention_program(phase), "generated wrap suffix program or mode differs")
    records = U._audit_packed_wire(program, "Q54 suffix coverage")
    allocations = tuple(event for event in reciprocal._allocation_events(program, q28) if event.event >= 69)
    order = tuple(range(69, 139))
    if q28:
        order = (*range(69, 111), W_FORK, *range(111, 139))
    require(tuple(event.event for event in allocations) == order, "generated wrap suffix allocation order differs")
    remaining = Counter(dep for event in allocations for dep in event.dependencies)
    live = dict(INPUTS)
    tracked = live.keys() | set(order)
    expected = [(i, "input", n) for i, n in INPUTS]
    census = []

    def boundary(i, action, j=0, switch_level=None):
        switch_bytes = None if switch_level is None else switch_level * measurement.LIMB_BYTES
        census.append((measurement.Site(i, action, j), live.copy(), switch_bytes))

    alignments = {i: (operand, source, target) for i, operand, source, target in ALIGNMENTS}
    for event in allocations:
        i, deps, n, out = event.event, event.dependencies, event.allocated, event.resident
        require(all(dep in live for dep in deps) and n == min(live[dep] for dep in deps),
                "generated wrap suffix allocation operands differ")
        if i == W_FORK:
            require(deps == (103,) and (n, out, remaining[103], live[110]) == (28, 27, 1, 27),
                    "generated wrap reciprocal fork differs")
            live[i] = n
            boundary(i, "fork")
            expected.append((i, "fork", n))
        else:
            require(levels[i] == (27 if q28 and 103 <= i <= 109 else out),
                    "generated wrap clear reference levels differ")
            op = unpack_from("<H", records[i - 3])[0]
            if i in alignments:
                operand, source, target = alignments[i]
                if q28 and i == 126:
                    operand = W_FORK
                require(operand in deps and live[operand] == source and target == n,
                        "generated wrap suffix alignment operands differ")
                expected.extend((i, "alignment-scaled", j) for j in range(source, target, -1))
                expected.append((i, "alignment-drop", target))
            if op == 5:
                count = 4 if i in LONG_ROTATIONS else 1
                for j in range(count):
                    if j == count - 1:
                        live[i] = n
                    boundary(i, "rotate", j, n)
                    expected.extend(((i, f"pre-rotate-{j}", n), (i, f"post-rotate-{j}", n)))
            else:
                live[i] = n
                boundary(i, "raw" if i == 133 else "arithmetic", switch_level=n if op == 1 else None)
                if op == 1:
                    expected.extend(((i, "pre-relin", n), (i, "post-relin", n)))
                if op == 3:
                    expected.append((i, "plaintext-product", n))
        if n != out:
            expected.append((i, "pre-drop", n))
            live[i] = out
            boundary(i, "drop")
        for dep in deps:
            remaining[dep] -= 1
            if not remaining[dep] and dep != 2:
                del live[dep]
        boundary(i, "after_last_use")
        expected.append((i, "output", out))

    boundary(138, "handoff")
    boundary(138, "return")
    observed = []
    for step in measurement.attention_boundaries(phase, index, q28=q28, delayed_score=delayed_score):
        if step.site.ssa < 69:
            continue
        owners = {i: n for i, n in step.owners if i in tracked}
        observed.append((step.site, owners, dict(step.footprint).get("basis_switch")))
    require(live == {2: 24, 138: 21} and observed == census,
            "generated wrap suffix census ordering, levels or last uses differ")
    require(len(expected) == (193 if q28 else 190), "generated wrap suffix check count differs")
    return expected


def _coverage(expected, trace):
    require([(c.ssa, c.state, c.towers) for c in trace] == expected,
            "generated wrap suffix trace ordering, levels or checks differ")


def _run_head(head, radii, public, *, q28=False, delayed_score=False):
    prefix, index, program, levels, caps = head
    parameters.check_profile(public)
    expected = _suffix_schedule(head, q28=q28, delayed_score=delayed_score)
    records = U._audit_packed_wire(program, "Q54 conditional wrap")
    delayed = U._check_delayed_value_schedule(program, U._delayed_value_schedule(program))
    q, p = (tuple(pair[0] for pair in basis) for basis in (public.q, public.p))
    moduli = {n: prod(q[:n]) for n in range(21, 37)}
    scales = {n: public.scale(n) for n in moduli}
    switch = {n: _switch_numerator(q[:n], p) for n in moduli}
    clear = {i: F(value) for i, value in caps}
    trace = []
    raw = set(range(126, 134))
    if q28:
        # Clear replay is eager. Its extents still describe the same real
        # arithmetic; execution selects the ordered Q28 prefix and a28².
        require(parameters.binary64(public.big(28) / q[27]) == scales[27],
                "generated wrap Q28 divided scale differs")
        raw.update(range(103, 111))
        levels = levels[:103] + (28,) * 7 + levels[110:] + (27,)
        clear[W_FORK] = clear[103]
    raw_output = raw - {110, 133}

    def check(ssa, state, level, scale, c, e):
        trace.append(_strict_check(prefix, index, ssa, state, level, moduli[level], scale, c, e))

    require(all(levels[i] == n for i, n in INPUTS), "generated wrap input levels differ")
    errors = {}
    for (i, n), radius in zip(INPUTS, radii, strict=True):
        errors[i] = radius
        check(i, "input", n, scales[n], clear[i], radius)
    alignments = {i: (W_FORK if q28 and i == 126 else operand, source, target)
                  for i, operand, source, target in ALIGNMENTS}
    require(tuple(i for i in range(69, 139) if unpack_from("<H", records[i - 3])[0] == 5) == ROTATIONS,
            "generated wrap rotation sites differ")
    for i in range(69, 139):
        op, left, rhs = unpack_from("<HHH", records[i - 3])
        if q28 and i == 126:
            require((op, left, rhs) == (1, 103, 2) and 103 not in errors,
                    "generated wrap retained W consumer differs")
            left = W_FORK
        level = levels[i]
        a = errors[left]
        if op == 5:
            steps = U.ROTATION_CHAINS.get(rhs, (rhs,)) if i not in delayed else delayed[i].rotations
            require(steps == (4,) * (4 if i in LONG_ROTATIONS else 1) and sum(steps) == rhs
                    and level == levels[left], "generated wrap physical rotation differs")
            require((i in raw) == (left in raw_output), "generated wrap rotation scale degree differs")
            scale = scales[level] ** (2 if i in raw else 1)
            for j, _ in enumerate(steps):
                check(i, f"pre-rotate-{j}", level, scale, clear[left], a)
                a = _up(a + switch[level] / scale)
                check(i, f"post-rotate-{j}", level, scale, clear[left], a)
            check(i, "output", level, scale, clear[i], a)
            errors[i] = a
            continue
        if op in (1, 3):
            n = levels[left] if op == 3 else min(levels[left], levels[rhs])
            require(level == n - (i not in raw) and left not in raw_output
                    and (op == 3 or rhs not in raw_output),
                    "generated wrap product scale or drop differs")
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
            require(level == n - (i == 133 or q28 and i == 110) and levels[rhs] == n
                    and (left in raw_output) == (rhs in raw_output) == (i in raw),
                    "generated wrap sum/drop levels or degrees differ")
            scale = scales[n] ** (2 if i in raw else 1)
            e = _up(a + errors[rhs])
        else:
            require(op in (2, 4) and level == levels[left] and left not in raw_output,
                    "generated wrap unary operation differs")
            n, scale = level, scales[level]
            e = _up(a + (base.E if op == 2 else 0))
        if n != level:
            check(i, "pre-drop", n, scale, clear[i], e)
            scale = scales[level]
            e = _after_drop(clear[i], e, public.product_drift(n), scale)
        check(i, "output", level, scale, clear[i], e)
        errors[i] = e
        if q28 and i == 110:
            # Retained W is copied only after the window drop. No window
            # addition/rotation noise is charged to this independent branch.
            w = errors.pop(103)
            check(W_FORK, "fork", 28, scales[28]**2, clear[W_FORK], w)
            check(W_FORK, "pre-drop", 28, scales[28]**2, clear[W_FORK], w)
            w = _after_drop(clear[W_FORK], w, public.product_drift(28), scales[27])
            check(W_FORK, "output", 27, scales[27], clear[W_FORK], w)
            errors[W_FORK] = w
    _coverage(expected, trace)
    return tuple(trace)


def _prefix_schedule(head, public, delayed_score):
    from examples.benchmarks import openfhe_q54_execution_error_score as score

    require(type(delayed_score) is bool, "expected exact delayed score mode")
    parameters.check_profile(public)
    program, order, levels = head.program, head.order, head.levels
    phase = head.phase.prefix - 4
    require(0 <= phase < len(U.TWO_DECODE_SHAPES)
            and (head.phase.active_rows, head.phase.prefix) == U.TWO_DECODE_SHAPES[phase]
            and _wire_digest(program) == head.phase.program and program == measurement._attention_program(phase),
            "generated prefix program or phase binding differs")
    U._check_delayed_value_order(program, order)
    records = U._audit_packed_wire(program, "Q54 prefix wrap")
    score._check_graph(records, levels, order)
    nodes = {ssa: unpack_from("<HHH", records[ssa - 3]) for ssa in order}
    raw, reduced, divided = measurement._score_schedule(nodes, order)
    require(all(levels[i] == 42 for i in raw), "generated prefix eager score levels differ")
    require(tuple(measurement.SCORE_DROPS_AFTER.items()) == _PREFIX_SCORE_DROPS
            and divided == float(public.scale(42)), "generated prefix score drop timing or divided scale differs")
    q = tuple(prime for prime, _ in public.q)
    for towers, states in ((43, raw), (42, reduced)):
        for ssa, state in states.items():
            _check_score_state(state, ssa, towers, public, q)

    # Compile check locations from the wire and the pinned allocation census,
    # independently of the error propagation and live-state transitions.
    physical = dict(measurement.SCORE_ROTATIONS)
    physical.update({55: (4,), 57: (4,), 58: (4,), 60: (4,) * 4})
    expected = [(i, "input", n) for i, n in PREFIX_INPUTS]
    events = []
    drops_after = dict(_PREFIX_SCORE_DROPS) if delayed_score else {}
    for i in order[:order.index(68) + 1]:
        op, left, rhs = nodes[i]
        raw_score = delayed_score and i in raw
        n = 43 if raw_score else levels[i] + (op in (1, 3))
        if i in PREFIX_ALIGNMENTS:
            _, source, target = PREFIX_ALIGNMENTS[i]
            expected.extend((i, "alignment-scaled", j) for j in range(source, target, -1))
            expected.append((i, "alignment-drop", target))
        if op == 5:
            require(physical.get(i) and sum(physical[i]) == rhs
                    and U.ROTATION_CHAINS.get(rhs, (rhs,)) == physical[i], "generated prefix physical rotations differ")
            for j in range(len(physical[i])):
                events.append((i, "rotate", j, n))
                expected.extend(((i, f"pre-rotate-{j}", n), (i, f"post-rotate-{j}", n)))
        else:
            events.append((i, "arithmetic", 0, n))
            if op == 1:
                expected.extend(((i, "pre-relin", n), (i, "post-relin", n)))
            if op == 3:
                expected.append((i, "plaintext-product", n))
        if op in (1, 3) and not raw_score:
            events.append((i, "drop", 0, n - 1))
            expected.append((i, "pre-drop", n))
            n -= 1
        events.append((i, "after_last_use", 0, n))
        expected.append((i, "output", n))
        if i in drops_after:
            owner = drops_after[i]
            events.append((owner, "drop", 0, 42))
            expected.extend(((owner, "pre-drop", 43), (owner, "score-drop", 42)))

    observed = []
    for boundary in measurement.attention_boundaries(phase, head.index, delayed_score=delayed_score):
        i, action, j = boundary.site.ssa, boundary.site.action, boundary.site.substep
        if action == "enter":
            require(all(dict(boundary.owners).get(ssa) == n for ssa, n in PREFIX_INPUTS),
                    "generated prefix census input levels differ")
            continue
        if i > 68:
            break
        owners = dict(boundary.owners)
        n = owners.get(i)
        if n is None and action == "rotate":
            n = owners.get(nodes[i][1])
        observed.append((i, action, j, n))
        score_drop = delayed_score and action == "drop" and i in reduced
        needs_state = delayed_score and (score_drop or i in raw and action in ("arithmetic", "rotate"))
        require(boundary.score_state == ((reduced if score_drop else raw)[i] if needs_state else None)
                and boundary.divided_scale == (divided if score_drop else None),
                "generated prefix census score state or divided scale differs")
    require(observed == events, "generated prefix census ordering, levels or drops differ")
    require(len(expected) == (191 if delayed_score else 188), "generated prefix check count differs")
    return records, nodes, physical, drops_after, expected


def _check_score_state(state, ssa, towers, public, q):
    degree = 2 if towers == 43 else 1
    scale = public.big(towers) if degree == 2 else public.scale(towers)
    require((state.ssa, state.level, state.degree, state.scale, state.basis, state.components, state.format)
            == (ssa, parameters.TOP - towers, degree, float(scale), q[:towers], 2, "evaluation"),
            "generated prefix score basis, degree, scale or format differs")


def _prefix_coverage(expected, trace):
    require([(c.ssa, c.state, c.towers) for c in trace] == expected,
            "generated prefix trace ordering, levels or checks differ")


def _run_prefix(head, radii, public, delayed_score):
    records, nodes, physical, drops_after, expected = _prefix_schedule(head, public, delayed_score)
    q, p = (tuple(pair[0] for pair in basis) for basis in (public.q, public.p))
    moduli = {n: prod(q[:n]) for n in range(34, 44)}
    scales = {n: public.scale(n) for n in moduli}
    switch = {n: _switch_numerator(q[:n], p) for n in moduli}
    clear = head.caps
    trace = []
    live = {}

    def check(ssa, state, level, scale, c, e):
        trace.append(_strict_check(head.phase.prefix, head.index, ssa, state, level, moduli[level], scale, c, e))

    def drop(ssa, n, error):
        # Use exact ring-value scale for the radius, not the rounded binary64
        # metadata above. Charge the signed gain to the nominal reset once.
        check(ssa, "pre-drop", n, scales[n]**2, clear[ssa], error)
        return _after_drop(clear[ssa], error, public.product_drift(n), scales[n - 1])

    for (ssa, n), radius in zip(PREFIX_INPUTS, radii, strict=True):
        require(head.levels[ssa] == n, "generated prefix input level differs")
        check(ssa, "input", n, scales[n], clear[ssa], radius)
        live[ssa] = (n, 1, radius)
    for i in head.order[:head.order.index(68) + 1]:
        op, left, rhs = nodes[i]
        n, degree, a = live[left]
        if op in (0, 1):
            right_n, right_degree, b = live[rhs]
            if i in PREFIX_ALIGNMENTS:
                operand, source, target = PREFIX_ALIGNMENTS[i]
                require(operand == left and (n, right_n, degree, right_degree) == (source, target, 1, 1),
                        "generated prefix alignment states differ")
                a = _align(i, clear[left], a, source, target, public, check)
                n = target
            require((n, degree) == (right_n, right_degree), "generated prefix binary input states differ")
            if op == 0:
                error = _up(a + b)
            else:
                require(degree == 1, "generated prefix product requires nominal degree one")
                degree = 2
                scale = scales[n]**2
                error = _up(base._product(clear[left], a, clear[rhs], b))
                # Check the decrypted polynomial both with the three raw
                # product components and after the two-component key switch.
                check(i, "pre-relin", n, scale, clear[i], error)
                error = _up(error + switch[n] / scale)
                check(i, "post-relin", n, scale, clear[i], error)
        elif op == 5:
            scale = scales[n]**degree
            error = a
            for j, _ in enumerate(physical[i]):
                check(i, f"pre-rotate-{j}", n, scale, clear[left], error)
                error = _up(error + switch[n] / scale)
                check(i, f"post-rotate-{j}", n, scale, clear[left], error)
        elif op == 3:
            require(degree == 1, "generated prefix plaintext product requires nominal degree one")
            lanes = np.frombuffer(records[i - 3], "<f8", offset=6)
            require(lanes.size and np.isfinite(lanes).all(), "generated prefix plaintext multiplier differs")
            coefficient = F(float(np.max(np.abs(lanes))))
            degree = 2
            error = _up(base._product(clear[left], a, coefficient, base.E))
            check(i, "plaintext-product", n, scales[n]**degree, clear[i], error)
        else:
            require(op in (2, 4, 6) and degree == 1, "generated prefix unary operation differs")
            error = _up(a + (base.E if op in (2, 6) else 0))

        raw_score = delayed_score and i <= 23
        if op in (1, 3) and not raw_score:
            error = drop(i, n, error)
            n, degree = n - 1, 1
        require((n, degree) == ((43, 2) if raw_score else (head.levels[i], 1)),
                "generated prefix output level or scale degree differs")
        check(i, "output", n, scales[n]**degree, clear[i], error)
        live[i] = (n, degree, error)
        if i in drops_after:
            owner = drops_after[i]
            drop_n, drop_degree, pending = live[owner]
            require((drop_n, drop_degree) == (43, 2), "generated prefix delayed drop owner differs")
            reduced = drop(owner, drop_n, pending)
            check(owner, "score-drop", 42, scales[42], clear[owner], reduced)
            live[owner] = (42, 1, reduced)
    _prefix_coverage(expected, trace)
    return tuple(trace), tuple(live[i][2] for i in (54, 68))


def prefix_sweep(input_radius, *, delayed_score=False):
    """Check SSA3–68 from a common conditional all-root Q/K input radius."""
    radius = base._snapshot_radius(input_radius, "expected exact nonnegative conditional Q/K radius")
    public = parameters.public_profile()
    return tuple((head.phase.prefix, head.index, *_run_prefix(head, (radius, radius), public, delayed_score))
                 for head, _ in _clear_replay())


def _bind_score_head(head, score_head):
    require((score_head.phase, score_head.index) == (head.phase, head.index)
             and tuple(map(_wire_digest, score_head.score)) == head.score_digests,
             "generated wrap score cut binding differs")


def _conditional_cut_radii(head, score_head, public):
    from examples.benchmarks import openfhe_q54_execution_error_score as score

    _bind_score_head(head, score_head)
    slots = score._slot_bounds(score_head, True, score._cubic_parameters(public, "generic"))
    return score.E54, F(max(slot.e68 for slot in slots), score.Q), F(1, 100_000)


def conditional_cut_sweep():
    """Separate suffix bound assuming same-head all-root E54 <= 5e-6 and V <= 1e-5."""
    from examples.benchmarks import openfhe_q54_execution_error_window as window

    public = parameters.public_profile()
    result = []
    for (head, suffix), score_head in zip(_clear_replay(), window._clear_heads(), strict=True):
        radii = _conditional_cut_radii(head, score_head, public)
        result.append((*suffix[:2], radii, _run_head(suffix, radii, public)))
    return tuple(result)


def sweep(input_radius):
    """Check six generated heads at a common exact complex-sup input radius."""
    radius = base._snapshot_radius(input_radius, "expected exact nonnegative conditional input radius")
    public = parameters.public_profile()
    parameters.check_profile(public)
    return tuple((*item[:2], _run_head(item, (radius,) * 3, public)) for item in _clear_heads())


@dataclass(frozen=True)
class IntegratedHead:
    prefix: int
    head: int
    cuts: tuple[F, F, F]  # SSA54, SSA68, resident V (SSA2).
    prefix_trace: tuple[Check, ...]
    suffix_trace: tuple[Check, ...]


@dataclass(frozen=True)
class IntegratedRow:
    prefix: int
    row: int  # Within this phase, zero-based. Both heads contribute.
    bound: F


@dataclass(frozen=True)
class IntegratedSweep:
    delayed_score: bool
    centered_cap: F
    query_radius: F
    key_radius: F
    value_radius: F
    heads: tuple[IntegratedHead, ...]
    rows: tuple[IntegratedRow, ...]


@cache
def _projection_reference():
    """Recompute provenance from the replay owners, independently of the charged projection."""
    from examples.benchmarks import openfhe_q54_execution_error_routed as routed
    from examples.benchmarks import openfhe_q54_execution_error_score as score
    from examples.benchmarks import openfhe_q54_execution_error_window as window

    replay = base.generated_replay()
    public = parameters.public_profile()
    cap = score.CENTERED_CAP * score.Q
    point = routed._point_radii(cap, cap, routed._digit_cap(public), public.scale(32))
    heads = []
    for ordinal, (clear, (projected, switches)) in enumerate(
            zip(window._clear_heads(), routed._heads(replay), strict=True)):
        budget = window._coupled_head(clear, ordinal, public=public)["joint"]
        radii = routed._fold_radii((point,) * len(switches), switches, routed.PERIOD)
        heads.append((clear, projected, budget, radii))
    return replay, tuple(heads)


def _bind_integrated_head(head, suffix, source, clear, projected):
    _bind_score_head(head, clear)
    require((source.prefix, source.index, source.program, source.levels)
            == (head.phase.prefix, head.index, head.program, head.levels[:55])
            and tuple(_wire_digest(data) if data else "" for data in source.endpoints) == head.prefix_digests,
            "generated wrap directed prefix binding differs")
    caps = dict(suffix[4])
    _, reference = _projection_reference()
    ordinal = 2 * (head.phase.prefix - 4) + head.index
    require(head.index in (0, 1) and 0 <= ordinal < len(reference), "generated wrap suffix binding differs")
    expected_clear, expected_projected, _, _ = reference[ordinal]
    require((projected.phase, projected.index) == (head.phase, head.index)
            and suffix[:4] == (head.phase.prefix, head.index, head.program, head.levels)
            and base._same_replay_value(projected, expected_projected)
            and base._same_replay_value(clear, expected_clear)
            and all(caps[i] == head.caps[i] for i in (2, 54, 68)),
             "generated wrap suffix binding differs")


def integrated_sweep(*, delayed_score, centered_cap=500, query_radius=0, key_radius=0, value_radius=F(1, 10**5)):
    """Compare generated row error and strict centered checks under shared assumptions.

    Only exact nonnegative input bounds enter. Orbit bytes, score slots,
    and suffix cuts are built and consumed here without external handoffs.
    The wrap trace uses generic unsigned charges and checks the Q28 delayed
    reciprocal in both score arms. The directed disks provide tighter cut
    bounds, and the charged row projection already uses delayed reciprocal.
    ``centered_cap`` varies only the directed prefix. The cubic, routed
    Q36/Q32 and downstream rounding profiles stay fixed.
    WrapRefusal identifies an unsafe state; rows above the error gate are
    returned separately. These are conditional decrypted-polynomial bounds.
    """
    from examples.benchmarks import openfhe_q54_execution_error_prefix as prefix
    from examples.benchmarks import openfhe_q54_execution_error_score as score

    require(type(delayed_score) is bool, "expected exact delayed score mode")
    cap = F(base._snapshot_radius(centered_cap, "invalid centered root cap"))
    require(cap <= base.N // 2, "invalid centered root cap")
    query, key, value = (F(base._snapshot_radius(r, f"invalid incoming {name} radius"))
                         for name, r in zip(("Q", "K", "V"), (query_radius, key_radius, value_radius), strict=True))
    projection = score._charged_suffix()
    replay, public, downstream = projection
    parameters.check_profile(public)
    require(public is parameters.public_profile(), "mixed integrated public profile")
    expected_replay, reference = _projection_reference()
    require(base._same_replay_value(replay, expected_replay), "generated wrap projection replay differs")
    cases = tuple(zip(_clear_replay(), prefix._clear_heads(), downstream, reference, strict=True))
    for (head, suffix), source, (clear, projected, budget, radii), (_, _, expected_budget, expected_radii) in cases:
        _bind_integrated_head(head, suffix, source, clear, projected)
        require(base._same_replay_value(budget, expected_budget), "generated wrap joint budget differs")
        require(base._same_replay_value(radii, expected_radii), "generated wrap routed radii differ")

    heads, score_slots = [], []
    for (head, suffix), source, (clear, _, _, _), _ in cases:
        trace, loose = _run_prefix(head, (query, key), public, delayed_score)
        orbit = prefix._head_radius(source, cap, delayed_score, prefix._bound(query), prefix._bound(key))
        e54, slots = score._physical_prefix_slots(clear, source, orbit, public)
        e68 = F(max(slot.e68 for slot in slots), score.Q)
        require(e54 <= loose[0] and e68 <= loose[1], "directed cuts exceed their checked prefix envelope")
        cuts = e54, e68, value
        continuation = _run_head(suffix, cuts, public, q28=True, delayed_score=delayed_score)
        heads.append(IntegratedHead(head.phase.prefix, head.index, cuts, trace, continuation))
        score_slots.append(slots)
    bounds = score._project_charged(projection, tuple(score_slots), v_radius=value)
    labels = ((h.phase.prefix, row) for h in replay.heads[::2] for row in range(h.phase.active_rows))
    rows = tuple(IntegratedRow(p, row, bound) for (p, row), bound in zip(labels, bounds, strict=True))
    return IntegratedSweep(delayed_score, cap, query, key, value, tuple(heads), rows)


def _integrated_comparison():
    from examples.benchmarks import openfhe_q54_execution_error_prefix as prefix
    from examples.benchmarks import openfhe_q54_execution_error_window as window

    print("Generated C500 prefix, Q36/Q32 centered B/A <= 1807, generic cubic, downstream C500, "
          "Q28 delayed reciprocal, V=1e-5. "
          "Rows combine both heads; indices are zero-based within phase.", flush=True)
    for delayed, radius in ((True, F(0)), (True, F(1, 4_000_000)), (False, F(0)),
                            (True, F(410, 10**8)), (True, F(412, 10**8))):
        label = f"{'delayed Q43' if delayed else 'eager Q42'}, Q=K={radius}"
        try:
            result = integrated_sweep(delayed_score=delayed, query_radius=radius, key_radius=radius)
        except (WrapRefusal, prefix.wrap.WrapRefusal) as exc:
            print(f"{label}: strict centered bound refused: {exc}", flush=True)
            continue
        print(label, flush=True)
        for head in result.heads:
            checks = tuple(c for c in (*head.prefix_trace, *head.suffix_trace) if c.headroom is not None)
            bits = min(c.headroom for c in checks)
            sites = ", ".join(f"SSA{c.ssa} {c.state} Q{c.towers}" for c in checks if c.headroom == bits)
            print(f"  prefix {head.prefix}/head {head.head}: {len(head.prefix_trace)}+{len(head.suffix_trace)} checks, "
                  f"{bits} bits at {sites}; "
                  f"SSA54/68 cut ceil in 1e-12: {list(map(base._ceil_units, head.cuts[:2]))}", flush=True)
        for i, row in enumerate(result.rows):
            verdict = "within gate" if row.bound <= window.GATE else "exceeds gate"
            print(f"  row {i} (prefix {row.prefix}/row {row.row}): "
                  f"{base._ceil_units(row.bound)}e-12, {verdict}", flush=True)
        worst = max(result.rows, key=lambda row: row.bound)
        print(f"  worst: prefix {worst.prefix}/row {worst.row}, {base._ceil_units(worst.bound)}e-12", flush=True)
    print("Conditional bounds:", "; ".join(prefix.OMITTED[:2]), flush=True)
    print("No checks before packed-input entry; no linked/native execution, allocation fit, Decode or activation.",
          flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", action="store_true", help="compare eager Q42 and delayed Q43 through SSA68")
    parser.add_argument("--conditional-cut", action="store_true", help="check suffix under separate same-head cuts")
    parser.add_argument("--integrated", action="store_true", help="generate and couple indexed row and no-wrap bounds")
    args = parser.parse_args()
    if args.integrated:
        _integrated_comparison()
        if not (args.prefix or args.conditional_cut):
            return
    if args.prefix:
        public = parameters.public_profile()
        for delayed in (False, True):
            label = "delayed Q43" if delayed else "eager Q42"
            print(f"{label}: conditional Q/K <= 1e-3 at all roots; generic switches and rounding")
            for result, (_, suffix) in zip(prefix_sweep(F(1, 1000), delayed_score=delayed),
                                           _clear_replay(), strict=True):
                prefix, head, trace, radii = result
                check = min((c for c in trace if c.headroom is not None), key=lambda c: c.headroom)
                print(f"  {prefix}/{head}: {len(trace)} checks, {check.headroom} bits at "
                      f"SSA{check.ssa} {check.state} Q{check.towers}")
                try:
                    continuation = _run_head(suffix, (*radii, F(1, 100_000)), public)
                except WrapRefusal as error:
                    print(f"    loose continuation refused: {error}")
                else:
                    print(f"    loose continuation: {len(continuation)} checks")
    if args.conditional_cut:
        print("Separate eager-reciprocal suffix: assume all-root SSA54 <= 5e-6 (including padding), "
              "V <= 1e-5, centered Q36 B/A <= 1807, and pinned key/secret caps; "
              "SSA68 comes from same-head routed score with generic cubic charges.")
        for prefix, head, radii, trace in conditional_cut_sweep():
            check = min((c for c in trace if c.headroom is not None), key=lambda c: c.headroom)
            print(f"  {prefix}/{head}: SSA68 <= {base._ceil_units(radii[1])}e-12, "
                  f"{len(trace)} checks, {check.headroom} bits at SSA{check.ssa} {check.state} Q{check.towers}")
    if args.prefix or args.conditional_cut:
        print("Conditional generated bounds only; no upstream cut certification or linked/native evidence.")
        return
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
