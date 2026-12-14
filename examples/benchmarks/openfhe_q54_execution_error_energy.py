"""Generated CPU-only input-RMS energy cut: ordinary Q53 vs delayed Q54.

Run: PYTHONPATH=python python -B -m examples.benchmarks.openfhe_q54_execution_error_energy

The remaining RMS wire is pinned and the two schedules rejoin at SSA34.
Error and centered wrap are evaluated through SSA33, including padding.
This is conditional arithmetic, not native scratch admission or RMS accuracy.

Fresh error is a complex disk at each physical root for the same pinned
generated plaintext, including zero padding and conjugates. Rotation caps
apply to both centered P lifts at every call, under the same matching secret
as relinearization. The two Q54 drops (one per arm) need their own c1 caps.
"""

import argparse
from dataclasses import dataclass
from fractions import Fraction as F
from hashlib import sha256
from math import ceil, prod
from struct import unpack_from

import numpy as np

from benchmarks.research.rosetta_public_encoder import binary64
from examples.benchmarks import openfhe_q54_execution_error as base
from examples.benchmarks import openfhe_q54_execution_error_parameters as parameters
from examples.benchmarks import openfhe_q54_execution_error_reciprocal as reciprocal
from examples.benchmarks import openfhe_q54_execution_error_repeat as repeat
from examples.benchmarks import openfhe_q54_execution_error_routed as routed
from examples.benchmarks import openfhe_q54_execution_error_wrap as wrap


U, require = base.upstream, base.prior.require
N, ORBIT, PERIOD = repeat.N, repeat.ORBIT, U.SLOTS
ROWS, WIDTH = U.ROWS, PERIOD // U.ROWS
SQUARE, CUT, REJOIN = 7, 33, 34
FRESH, CAP = F(1, 2**29), 500
KEYS = {4: 625, 32: 61313, 64: 139009, 256: 162817,
        512: 63489, 2048: 253953}
_ROTATIONS_SOURCE_PIN = (
    "\n    static std::vector<int32_t> rotations(KeyStage stage) {",
    "\n    }",
    "f9bec5a79139dd539c29e6e2c49fc63766992a8aff51b107084cc2a96c54556e",
)
INPUT_PINS = (
    "c1de21565d6b5dd632c6d8cf7a76afddc57fd98d0230351a23fc246ba8f0883a",
    "386aac34de0a90cb068757eda998d03b6d53c1693900c47eb2ca51e574e67d16",
    "f7fd9ef4b35fc029ce4de1b402f5de3dc90e037b829b459361d63132126bfc45",
)
PLAN_PINS = (
    "3d72b1c9bded061d6d5ad2cc9c00048e14d295c7e4874abc3fee09dfc1816f42",
    "48f2ab852f9591f5c43900e513112044d5c503400df025641ddbe4332bdca9d3",
    "48f2ab852f9591f5c43900e513112044d5c503400df025641ddbe4332bdca9d3",
)


@dataclass(frozen=True)
class Level:
    towers: int
    degree: int
    physical: F  # Exact energy scale; suffix products are declared scale only.
    nominal: F


@dataclass(frozen=True)
class Owner:
    ssa: int  # Birth is allocation at this SSA (0 is fresh input).
    last: int  # Retire after this step; terminal handoff is one past the final SSA.
    before: Level
    after: Level


@dataclass(frozen=True)
class AlignmentClone:
    edge: str
    source: int
    source_towers: int
    target_towers: int


@dataclass(frozen=True)
class LiveStep:
    ssa: int
    operands: tuple[int, ...]
    held: tuple[int, ...]  # SSA owners live before allocating this result.
    post_towers: int
    pre_towers: int
    alignment: AlignmentClone | None = None

    @property
    def clone_towers(self):
        return self.pre_towers + (self.alignment.source_towers if self.alignment else 0)

    @property
    def values(self):
        return len(self.held) + 1

    @property
    def clone_values(self):
        return self.values + (self.alignment is not None)


@dataclass(frozen=True)
class Ledger:
    owners: tuple[Owner, ...]
    steps: tuple[LiveStep, ...]

    @property
    def energy_peak(self):
        return max(step.post_towers for step in self.steps[:CUT + 1])

    @property
    def post_peak(self):
        return max(step.post_towers for step in self.steps)

    @property
    def pre_peak(self):
        return max(step.pre_towers for step in self.steps)

    @property
    def clone_peak(self):
        return max(step.clone_towers for step in self.steps)

    @property
    def value_peak(self):
        return max(step.values for step in self.steps)

    @property
    def clone_value_peak(self):
        return max(step.clone_values for step in self.steps)


def _dependencies(record):
    op, left, rhs = record
    return (left, rhs) if op in (0, 1) else (left,)


def _uses(records):
    uses = [[] for _ in range(len(records) + 1)]
    for ssa, record in enumerate(records, 1):
        for index in _dependencies(record):
            require(0 <= index < ssa, "invalid RMS dependency")
            uses[index].append(ssa)
    require(all(uses[:-1]), "unused RMS owner")
    return tuple(tuple(sites) for sites in uses)


def _last_uses(records):
    return tuple(sites[-1] for sites in _uses(records)[:-1]) + (len(records) + 1,)


def _drop_gain(public, n):
    return 1 + public.product_drift(n)


def _states(records, public, drops, *, delayed_gamma=False):
    require(drops in ((SQUARE,), (CUT,)), "wrong energy drop site or multiplicity")
    terminal = len(records)
    if delayed_gamma:
        require(terminal > REJOIN and records[-1] == (3, terminal - 1, 0),
                "wrong RMS gamma handoff operation")
    scale = public.scale(54)
    raw = Level(54, 2, scale**2, public.big(54))
    prime = public.q[53][0]
    # Native divides the binary64 metadata, while the decrypted polynomial
    # divides its true A54² scale by the exact prime before canonical reset.
    require(raw.nominal == binary64(raw.physical) != raw.physical
            and binary64(raw.nominal / prime) == public.scale(53), "wrong energy metadata scale")
    entry = Level(54, 1, scale, scale)
    states = [(entry, entry)]
    for ssa, record in enumerate(records, 1):
        op = record[0]
        operands = tuple(states[index][1] for index in _dependencies(record))
        left = operands[0]
        n = min(state.towers for state in operands)
        scale = public.scale(n)
        if ssa == SQUARE:
            require(op == 1 and operands == (entry, entry), "wrong raw square inputs")
            before = raw
        elif SQUARE < ssa <= CUT:
            require(op in (0, 5) and all(state == left for state in operands),
                    "energy route mixes level, degree or scale")
            before = left
        elif op in (1, 3):
            require(all(state.degree == 1 for state in operands), "RMS multiply needs canonical inputs")
            before = Level(n, 2, scale**2, public.big(n))
        else:
            before = Level(n, 1, scale, scale)
        reduction = (ssa in drops or (ssa > CUT and op in (1, 3))) and not (
            delayed_gamma and ssa == terminal
        )
        if reduction:
            scale = public.scale(n - 1)
            after = Level(n - 1, 1, scale, scale)
        else:
            after = before
        states.append((before, after))
    require(states[CUT][1].towers == 53 and states[REJOIN][1].towers == 52,
            "wrong RMS rejoin or terminal")
    if delayed_gamma:
        n = U.RMS_TOWERS + 1
        scale = public.scale(n)
        gamma = Level(n, 2, scale**2, public.big(n))
        require(states[-2][1] == Level(n, 1, scale, scale) and states[-1] == (gamma, gamma),
                "wrong raw RMS gamma handoff state")
    else:
        require(states[-1][1].towers == U.RMS_TOWERS, "wrong RMS rejoin or terminal")
    return tuple(states)


def _ledger(records, states, last, *, delayed_gamma=False):
    require(last == _last_uses(records), "stale RMS owner lifetimes")
    owners = tuple(Owner(ssa, end, *state) for ssa, (end, state) in enumerate(zip(last, states, strict=True)))
    terminal = len(records) if delayed_gamma else 72
    result = owners[-1]
    require(result.ssa == terminal
            and (result.after.towers, result.after.degree) == (U.RMS_TOWERS + delayed_gamma, 1 + delayed_gamma)
            and (not delayed_gamma or result.before == result.after),
            "unexpected terminal RMS owner state")
    live = {0}
    steps = [LiveStep(0, (), (), owners[0].after.towers, owners[0].before.towers)]
    for owner in owners[1:]:
        ssa = owner.ssa
        operands = _dependencies(records[ssa - 1])
        require(set(operands) <= live, "RMS operand retired before use")
        alignment = None
        if len(operands) == 2:
            left, right = (owners[index].after for index in operands)
            if left.towers != right.towers:
                require(left.degree == right.degree == 1, "RMS alignment needs canonical inputs")
                if left.towers > right.towers:
                    alignment = AlignmentClone("left", operands[0], left.towers, right.towers)
                else:
                    alignment = AlignmentClone("right", operands[1], right.towers, left.towers)
        held = sum(owners[index].after.towers for index in live)
        steps.append(LiveStep(ssa, operands, tuple(sorted(live)), held + owner.after.towers,
                              held + owner.before.towers, alignment))
        live.add(ssa)
        live = {index for index in live if owners[index].last > ssa}
    require(live == {terminal}, "unexpected terminal RMS owners")
    return Ledger(owners, tuple(steps))


def audit_delayed_rms_liveness(plan, *, rms_rescale=1):
    """Audit a packed refined RMS plan with delayed energy and projection-owned gamma drops.

    Charge two-component SSA owners through their final read, the unreduced
    result, and one full source-basis clone for each mixed-level binary op
    (including right alignments). Full clone overlap conservatively combines
    allocation before trim with the result before reduction, even if those
    stages are disjoint or the clone becomes the result in place. Plaintexts,
    keys, external owners, extra product components, and kernel/allocator
    scratch are outside this logical model. In particular, the baseline
    native delayed RMS path admits left alignments only.
    """
    require(type(rms_rescale) is int and rms_rescale in (1, 4), "unsupported RMS liveness rescale")
    label = "Q54 refined RMS liveness"
    quote = U._packed_admission(plan, label, (U.Q,), U.RMS_TOWERS,
                                operation_cap=U._RMS_OPERATIONS, tower_cap=U._RMS_LIVE_TOWERS)
    records = tuple(unpack_from("<HHH", record) for record in U._audit_packed_wire(plan, label))
    scale_ssa, terminal = (6, 101) if rms_rescale == 1 else (4, 102)
    require(len(records) == terminal, "wrong refined RMS operation count")
    _route(records)
    uses = _uses(records)
    require(records[-2] == (1, scale_ssa, terminal - 2)
            and uses[4] == ((5, 5) if rms_rescale == 1 else (5, 5, terminal - 1))
            and uses[6] == ((7, 7, terminal - 1) if rms_rescale == 1 else (7, 7)),
            "wrong refined RMS final multiply operands or gain lifetimes")
    public = parameters.public_profile()
    states = _states(records, public, (CUT,), delayed_gamma=True)
    ledger = _ledger(records, states, _last_uses(records), delayed_gamma=True)
    require(ledger.steps[-2].alignment == AlignmentClone("left", scale_ssa, 54, 47),
            "wrong refined RMS final left alignment")
    require(ledger.value_peak == quote["live_values"], "refined RMS SSA value quote differs")
    require(ledger.clone_peak <= U._RMS_LIVE_TOWERS and ledger.clone_value_peak <= U._LIVE_VALUES,
            f"refined RMS clone liveness {ledger.clone_value_peak}/{U._LIVE_VALUES} values, "
            f"{ledger.clone_peak}/{U._RMS_LIVE_TOWERS} towers")
    return ledger


def _orbit():
    exponents = 2 * np.asarray(repeat._roots(), dtype=np.int64) + 1
    exponents.setflags(write=False)
    return exponents


def _check_keys(keys, exponents):
    require(exponents.shape == (ORBIT,) and np.array_equal(exponents, _orbit()),
            "wrong RMS physical slot orbit")
    require(ORBIT == 65536 and PERIOD == 4096 and ORBIT // PERIOD == 16
            and (4, 32, 64, 256, 512, 2048) == tuple(keys)
            and set(keys) <= set(U.ROTATION_KEYS), "wrong RMS rotation keys")
    for step, index in keys.items():
        require(index == pow(5, step, 2 * N)
                and np.array_equal(np.roll(exponents, -step), exponents * index % (2 * N)),
                "wrong RMS key index or rotation sign")


def _route(records):
    # Track exact shifts of SSA7 separately from each physical key injection.
    # Independent feature-axis doubling oracle checks the ordered reads.
    require(records[:6] == tuple((0, i, i) for i in range(6))
            and records[6] == (1, 6, 6) and records[CUT] == (3, CUT, 0),
            "wrong RMS energy endpoints")
    routes = {SQUARE: {SQUARE: (0,)}}
    steps = []
    current = SQUARE
    for ssa in range(SQUARE + 1, CUT + 1):
        op, left, rhs = records[ssa - 1]
        require(left in routes, "wrong RMS energy route")
        if op == 5 and rhs in KEYS:
            require(left == ssa - 1, "wrong RMS rotation chain")
            terms = {site: tuple(k + rhs for k in offsets) for site, offsets in routes[left].items()}
            terms[ssa] = (0,)
            steps.append((ssa, rhs))
        else:
            require(op == 0 and left == current and rhs == ssa - 1 and rhs in routes,
                    "wrong RMS energy add route")
            terms = routes[left].copy()
            for site, offsets in routes[rhs].items():
                terms[site] = terms.get(site, ()) + offsets
            expected = tuple(range(0, 2 * len(routes[left][SQUARE]) * ROWS, ROWS))
            require(terms[SQUARE] == expected, "wrong RMS feature reduction offsets")
            current = ssa
        routes[ssa] = terms
    terminal = routes[CUT]
    require(terminal[SQUARE] == tuple(range(0, PERIOD, ROWS))
            and len(steps) == 16 and sum(len(terminal[i]) for i, _ in steps) == 1681,
            "wrong RMS rotation count or routed use count")
    return routes, tuple(steps)


@dataclass(frozen=True)
class Point:
    square_sum: np.ndarray  # Exact squared x64 numerators.
    abs_sum: np.ndarray  # Exact absolute x64 numerators.
    count: int  # Distinct source terms, including source padding.
    bias_sum: np.ndarray  # Physical unsigned P bias for rotation injections.
    uses: int
    denominator: int = 16  # Generated x64 units; descriptor inputs choose their own.

    def square_endpoint(self, direction):
        if self.square_sum.dtype != object:
            return self.square_sum / self.denominator**2
        return _dyadic_endpoint(self.square_sum, self.denominator**2, direction)

    def square_box(self):
        return self.square_endpoint(-1), self.square_endpoint(1)

    def abs_upper(self):
        if self.abs_sum.dtype != object:
            return self.abs_sum / self.denominator
        return _dyadic_endpoint(self.abs_sum, self.denominator, 1)

    def other_abs_upper(self, y):
        if self.abs_sum.dtype != object:
            # Generated bounded int64 terms are exactly representable here.
            return self.abs_upper()[:PERIOD] - abs(y)
        # Remove the offset-zero term before conversion, keeping it available
        # for the signed joint direct/energy coefficient.
        local, denominator = _dyadic_numerators(y, denominator=self.denominator)
        return _dyadic_endpoint(self.abs_sum - abs(local), denominator, 1)


def _dyadic_endpoint(numerators, denominator, direction):
    return np.fromiter((U._outward_float(F(value, denominator), direction) for value in numerators),
                       dtype=np.float64, count=numerators.size)


def _dyadic_numerators(values, *, denominator=None):
    ratios = tuple(float(value).as_integer_ratio() for value in values)
    if denominator is None:
        denominator = max(d for _, d in ratios)
    require(all(denominator % d == 0 for _, d in ratios), "incompatible RMS dyadic denominator")
    # Python integers preserve mixed exponents through all sums and squares.
    return np.fromiter((n * (denominator // d) for n, d in ratios), dtype=object, count=values.size), denominator


def _fold_points(records, routes, bias, signed, denominator):
    points = {SQUARE: Point(signed**2, abs(signed), 1, np.zeros_like(bias), 0, denominator)}
    for ssa in range(SQUARE + 1, CUT + 1):
        op, left, rhs = records[ssa - 1]
        a = points[left]
        if op == 5:
            point = Point(np.roll(a.square_sum, -rhs), np.roll(a.abs_sum, -rhs), a.count,
                          np.roll(a.bias_sum, -rhs) + bias, a.uses + 1, denominator)
        else:
            b = points[rhs]
            point = Point(a.square_sum + b.square_sum, a.abs_sum + b.abs_sum, a.count + b.count,
                          a.bias_sum + b.bias_sum, a.uses + b.uses, denominator)
        require(point.count == len(routes[ssa][SQUARE])
                and point.uses == sum(len(offsets) for site, offsets in routes[ssa].items() if site != SQUARE),
                "RMS routed error differs")
        points[ssa] = point
    point = points[CUT]
    # Independent direct sums across the feature axis and every replica,
    # plus an independent fold of each key injection on the full orbit.
    exact = (signed[:PERIOD].reshape(WIDTH, ROWS)**2).sum(axis=0)
    absolute = abs(signed[:PERIOD].reshape(WIDTH, ROWS)).sum(axis=0)
    by_offset = sum(np.roll(bias, -shift) for site, offsets in routes[CUT].items()
                    if site != SQUARE for shift in offsets)
    require(np.array_equal(point.square_sum, np.tile(exact, signed.size // ROWS))
            and np.array_equal(point.abs_sum, np.tile(absolute, signed.size // ROWS))
            and np.array_equal(point.bias_sum, by_offset), "wrong RMS energy or switch replica fold")
    return points


def _points(records, source, routes, bias):
    x = np.tile(source, ORBIT // PERIOD)
    signed = (x * 1024).astype(np.int64)
    require(np.array_equal(signed / 1024, x), "generated RMS input differs from exact dyadic grid")
    points = _fold_points(records, routes, bias, signed, 16)
    y = U._point(x * 64)
    boxes = {SQUARE: U._times(y, y)}
    for ssa in range(SQUARE + 1, CUT + 1):
        op, left, rhs = records[ssa - 1]
        box = U._roll_box(boxes[left], rhs) if op == 5 else U._plus(boxes[left], boxes[rhs])
        exact = points[ssa].square_endpoint(1)
        require(np.all(box[0] <= exact) and np.all(exact <= box[1]), "RMS exact clear differs")
        boxes[ssa] = box
    return points


def _bound_points(records, source, rows):
    """Fold actual packed x64 clear numerators, retaining full-orbit switch bias."""
    _check_keys(KEYS, _orbit())
    routes, _ = _route(records)
    # Scale by a power of two, exact for widened finite float32 operands.
    signed, denominator = _dyadic_numerators(source * 64)
    bias = np.asarray(routed._bias_radii(), dtype=np.int64)
    points = _fold_points(records, routes, bias, signed, denominator)
    # Check the approximation domain against exact sums before the affine
    # packed coefficients and their separately modeled encoding errors.
    low, high = U.SCALED_ENERGY_RANGE
    offset = F(U.EPSILON) * 64**2
    require(all(low <= F(value, denominator**2 * U.HIDDEN) + offset <= high
                for value in points[CUT].square_sum[:rows]), "bound RMS input energy outside public domain")
    return points


@dataclass(frozen=True)
class Charges:
    fresh: F
    relin: F
    rotation: F
    remainder: F
    drift: F

    @property
    def total(self):
        return self.fresh + self.relin + self.rotation + self.remainder + self.drift


@dataclass(frozen=True)
class Result:
    ledger: Ledger
    active: Charges
    padding: Charges | None
    trace: tuple[wrap.Check, ...]


@dataclass(frozen=True)
class Phase:
    prefix: int
    rows: int
    energy: tuple[F, ...]
    ordinary: Result
    delayed: Result


def _bounds(prefix, records, points, rows, public, drops, fresh, cap, rem):
    states = _states(records, public, drops)
    ledger = _ledger(records, states, _last_uses(records))
    q, p = (tuple(m for m, _ in basis) for basis in (public.q, public.p))
    moduli = {n: prod(q[:n]) for n in (53, 54)}
    nums = {n: wrap._switch_numerator(q[:n], p) for n in moduli}
    # Keep both digits' generic key-error cost. For rotations only, replace
    # the generic unsigned P tail by the per-destination centered cap plus
    # the shared directed unsigned bias. A alone multiplies the secret.
    digits = {n: nums[n] - 20 * N * (1 + base.S) for n in moduli}
    remainder = reciprocal._centered_alignment_sup(rem) * base.D
    relin = nums[54]  # Generic unsigned P lift for s² -> s; no centered relin premise.
    out = public.scale(53)
    gain = _drop_gain(public, 54)
    trace = []
    delayed = drops == (CUT,)

    def check(ssa, label, towers, scale, clear, error):
        trace.append(wrap._strict_check(prefix, None, ssa, label, towers, moduli[towers], scale, clear, error))

    a54 = public.scale(54)
    for ssa in range(7):
        factor = 2**ssa
        check(ssa, "fresh input" if ssa == 0 else "exact double", 54, a54, F(factor, 64), factor * fresh)

    def charge(point, select, *, raw):
        clear = F(int(np.max(point.square_sum[select])), 256)
        abs_sum = F(int(np.max(point.abs_sum[select])), 16)
        k, m = point.count, point.uses
        e = 64 * fresh
        # Distinct source terms: 2|x|e on active inputs; e² even on padding.
        input_debt = 2 * abs_sum * e + k * e**2
        n = 54 if delayed else 53
        switch = m * (digits[n] + (1 + base.S) * cap) + (1 + base.S) * int(np.max(point.bias_sum[select]))
        if raw:
            return clear, Charges(input_debt, k * relin / a54**2,
                                  switch / a54**2, F(0), F(0))
        return clear, Charges(gain * input_debt, k * relin / (q[53] * out),
                              switch / (q[53] * out if delayed else out),
                              remainder * (1 if delayed else k) / out, abs(gain - 1) * clear)

    for ssa, point in points.items():
        before, after = states[ssa]
        clear, debt = charge(point, slice(None), raw=before.degree == 2)
        if ssa == SQUARE:
            check(ssa, "square before relinearization", 54, before.physical, clear, debt.fresh)
        check(ssa, "after relinearization" if ssa == SQUARE else "after energy operation",
              before.towers, before.physical, clear, debt.total)
        if ssa in drops:
            check(ssa, "predivision with centered remainder", 54, before.physical,
                  clear, debt.total + remainder / before.physical)
            clear, debt = charge(point, slice(None), raw=False)
            check(ssa, "after drop and canonical reset", after.towers, after.physical, clear, debt.total)
    active = np.arange(ORBIT) % ROWS < rows
    terminal = points[CUT]
    return Result(ledger, charge(terminal, active, raw=False)[1],
                  None if rows == ROWS else charge(terminal, ~active, raw=False)[1], tuple(trace))


def _check_provider():
    source_text = base._PROVIDER.read_text()
    base._check_source(source_text)
    start, end, digest = _ROTATIONS_SOURCE_PIN
    begin = source_text.find(start)
    finish = source_text.find(end, begin + len(start)) if begin >= 0 else -1
    in_block_comment = source_text.rfind("/*", 0, begin) > source_text.rfind("*/", 0, begin)
    require(source_text.count(start) == 1 and finish >= 0 and not in_block_comment,
            "wrong provider Norm key inventory")
    rotations = source_text[begin + 1:finish + len(end)]
    keys = ", ".join(map(str, KEYS))
    require(sha256(rotations.encode()).hexdigest() == digest
            and f"            case KeyStage::Norm: return {{{keys}}};" in rotations.splitlines(),
            "wrong provider Norm key inventory")


def _generated():
    """Derive fresh point maps and arrays for each replay."""
    _check_provider()
    _check_keys(KEYS, _orbit())
    bias = np.asarray(routed._bias_radii(), dtype=np.int64)
    staged, binding, skip = U._generated_composition_operands()
    candidate = U._checked_generated_candidate(staged, binding, skip)
    cases = []
    for i, ((rows, prefix), (source, plan, *_)) in enumerate(zip(U.TWO_DECODE_SHAPES, candidate.phases, strict=True)):
        require(sha256(source.tobytes()).hexdigest() == INPUT_PINS[i]
                and sha256(plan).hexdigest() == PLAN_PINS[i], "wrong generated RMS source or plan pin")
        records = tuple(unpack_from("<HHH", r) for r in U._audit_packed_wire(plan, "Q54 RMS energy"))
        require(len(records) == 72 and candidate.quotes[i]["input_norm"]["live_towers"] == 634
                and not source.reshape(WIDTH, ROWS)[U.HIDDEN:].any()
                and not source.reshape(WIDTH, ROWS)[:, rows:].any()
                and np.max(np.abs(source)) <= 1 / 64, "wrong generated RMS plan, source or padding")
        result, _, _ = U._program(plan, (U._point(source),), (54,), U.RMS_TOWERS, rows=rows)
        require(result is not None, "pinned RMS clear domain refused")
        routes, _ = _route(records)
        points = _points(records, source, routes, bias)
        for point in points.values():
            for data in (point.square_sum, point.abs_sum, point.bias_sum):
                data.setflags(write=False)
        cases.append((rows, prefix, records, points))
    return tuple(cases)


def compare(*, fresh_radius=FRESH, switch_cap=CAP, remainder_cap=CAP):
    """Replay pinned phases under independent fresh-input, switch and drop caps."""
    fresh, cap, rem = (F(base._snapshot_radius(value, f"expected exact nonnegative {name}"))
                       for value, name in ((fresh_radius, "fresh radius"), (switch_cap, "switch cap"),
                                           (remainder_cap, "remainder cap")))
    public = parameters.public_profile()
    q, p = (tuple(m for m, _ in basis) for basis in (public.q, public.p))
    require(tuple(len(q[i:min(i + 27, n)]) for n in (54, 53) for i in (0, 27)) == (27, 27, 27, 26)
            and len(p) == 20, "wrong Q54/Q53 HYBRID digit or P basis")
    result = []
    for rows, prefix, records, points in _generated():
        ordinary, delayed = (_bounds(prefix, records, points, rows, public, drops, fresh, cap, rem)
                             for drops in ((SQUARE,), (CUT,)))
        require(ordinary.ledger.owners[REJOIN:] == delayed.ledger.owners[REJOIN:],
                "RMS suffix owners differ after rejoin")
        result.append(Phase(prefix, rows, tuple(F(int(a), 256) for a in points[CUT].square_sum[:ROWS]),
                            ordinary, delayed))
    return tuple(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh-radius", type=F, default=FRESH)
    parser.add_argument("--switch-cap", type=F, default=CAP)
    parser.add_argument("--remainder-cap", type=F, default=CAP)
    args = parser.parse_args()
    print(f"Conditional: fresh A54 radius {args.fresh_radius}; secret <= {base.S}; key coeffs <=39; "
          f"rotation centered B/A <= {args.switch_cap}; drop c1 <= {args.remainder_cap}, c0 <= N/2.")
    print("65536 physical slots plus conjugates, 16 replicas; 16 rotation calls / 1681 routed uses.")
    print(f"Norm key indices by positive rotation: {KEYS}")
    print("Q54 digits 27+27, Q53 digits 27+26, common P20; relin uses generic unsigned P bound.")
    public = parameters.public_profile()
    q54 = public.q[53][0]
    print(f"A54={public.scale(54)}, raw physical={public.scale(54)**2}, metadata={public.big(54)}; "
          f"divide by {q54}, binary64 metadata resets to A53={public.scale(53)}, "
          f"physical gain={_drop_gain(public, 54)}.")
    for phase in compare(**vars(args)):
        print(f"prefix {phase.prefix}, clear energy {phase.energy}:")
        for name, result in (("ordinary", phase.ordinary), ("delayed", phase.delayed)):
            owners = result.ledger
            bits = min(c.headroom for c in result.trace if c.headroom is not None)
            print(f"  {name}: towers energy {owners.energy_peak}, full post/pre {owners.post_peak}/{owners.pre_peak}; "
                  f"{len(result.trace)} centered checks, min {bits} bits")
            for region, charge in (("active", result.active), ("padding", result.padding)):
                if charge is not None:
                    units = tuple(ceil(v * 10**15) for v in
                                  (charge.rotation, charge.fresh, charge.relin, charge.remainder, charge.drift,
                                   charge.total))
                    print(f"    {region} <= {units}e-15 (rotation, fresh, relin, remainder, drift, total)")
    print("Logical two-component owner towers only; actual encrypted ingress, keys, drop remainders, "
          "native scratch and downstream RMS accuracy remain to qualify.")


if __name__ == "__main__":
    main()
