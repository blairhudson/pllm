"""Generated Q32 switch sensitivity at SSA82, separate from P-tail fixture checks."""

from dataclasses import dataclass
from fractions import Fraction as F
from functools import cache
from math import ceil, prod
from struct import unpack_from

from examples.benchmarks import openfhe_q54_execution_error as base
from examples.benchmarks import openfhe_q54_execution_error_parameters as parameters
from examples.benchmarks import openfhe_q54_execution_error_reciprocal as reciprocal
from examples.benchmarks import openfhe_q54_execution_error_residual as residual
from examples.benchmarks import openfhe_q54_lift_bound as lift


N = base.N
SLOTS = N // 2
PERIOD = 4096
Q50 = lift.S
CENTERED_CAP = 1600
KEY_CAP = F(65, 1000)
_DIGITS = (27, 5)
_AUTOMORPHISM = 625
_ROTATION_INPUTS = {76: 75, 78: 77, 79: 78, 81: 80}
_PHYSICAL = ((76, 0, (0, 8, 16, 24)), (78, 0, (4, 20)), (79, 0, (0, 16)),
             (81, 0, (12,)), (81, 1, (8,)), (81, 2, (4,)), (81, 3, (0,)))


def _window_switches(head, program):
    upstream = base.upstream
    records = upstream._audit_packed_wire(program, "Q32 H window")
    allocations = {event.event: event for event in reciprocal._allocation_events(program, True)}
    base.prior.require(allocations[75].resident == 32, "wrong Q32 H input level")
    terms = {75: {}}
    for ssa in range(76, 83):
        op, lhs, rhs = unpack_from("<HHH", records[ssa - 3])
        base.prior.require(op in (0, 5) and lhs in terms and (op != 0 or rhs in terms)
                           and allocations[ssa].resident == 32, "wrong Q32 H window graph or level")
        routes = terms[lhs].copy()
        if op == 5:
            base.prior.require(_ROTATION_INPUTS.get(ssa) == lhs, "wrong Q32 H rotation input")
            for substep, step in enumerate(upstream.ROTATION_CHAINS.get(rhs, (rhs,))):
                base.prior.require(step == 4, "wrong Q32 H physical rotation")
                routes = {site: tuple(offset + step for offset in offsets) for site, offsets in routes.items()}
                routes[ssa, substep] = (0,)
        else:
            for site, offsets in terms[rhs].items():
                routes[site] = routes.get(site, ()) + offsets
        terms[ssa] = routes
    routes = terms[82]
    reference = tuple((s.site - 28, s.substep, tuple(sorted(s.offsets)))
                      for s in reciprocal._window_switches(head))
    actual = tuple((site, substep, tuple(sorted(offsets))) for (site, substep), offsets in routes.items())
    # Match by physical emission order: addition operand order can differ.
    actual = tuple(sorted(actual))
    base.prior.require(actual == reference == _PHYSICAL, "wrong Q32 H offset or physical substep schedule")
    base.prior.require(parameters.TOP - 32 == 22 and pow(5, 4, 2 * N) == _AUTOMORPHISM,
                       "wrong Q32 H level or key index")
    return tuple(base.Switch("Attention/H", site, substep, 4, 32, 1, offsets)
                 for site, substep, offsets in actual)


def _heads(replay):
    trusted = base._trusted_replay(replay)
    programs = dict(zip((head.phase for head in trusted.heads[::2]), trusted.programs, strict=True))
    return tuple((head, _window_switches(head, programs[head.phase])) for head in trusted.heads)


def _digit_cap(public):
    parameters.check_profile(public)
    q = tuple(prime for prime, _ in public.q[:32])
    p = tuple(prime for prime, _ in public.p)
    digits = q[:27], q[27:]
    base.prior.require(tuple(map(len, digits)) == _DIGITS and p == lift.P_BASIS,
                       "wrong ordered Q32 digits or P basis")
    # The unsigned complement lift for each digit is < len(digit)*prod(digit).
    # Charge coefficient noise <=39, two ring-dimension factors, and one P-down.
    bound = F(39 * N**2 * sum(len(digit) * prod(digit) for digit in digits), prod(p))
    base.prior.require(bound <= KEY_CAP, "Q32 key contribution exceeds fixed cap")
    return bound


def _bias_radius(size, root):
    """Bound the unsigned lift bias 10 times the all-ones polynomial at this root."""
    base.prior.require(type(root) is int and 0 <= root < size, "invalid odd-root index")
    r = min(2 * root + 1, 2 * size - 2 * root - 1)
    # At an odd root the geometric sum has magnitude 1/sin(pi*r/(2*N)).
    # For r/N <= 1/128, x < 1/64 and sin(x) >= x*(1-x²/6).
    # Beyond that range use sin(x) >= 2*x/pi on [0, pi/2].
    if 128 * r <= size:
        base.prior.require(F(637, 1000) * F(314159, 200000) * (1 - F(1, 6 * 64**2)) >= 1,
                           "small-root sine bound insufficient")
        return 10 * ceil(F(637 * size, 1000 * r))
    return 10 * ceil(F(size, r))


def _fold_radii(points, switches, period):
    actual = tuple((s.site, s.substep, s.offsets) for s in switches)
    base.prior.require(actual == _PHYSICAL and all(s.towers == 32 and s.degree == 1 and s.rotation == 4
                                                  for s in switches), "wrong routed Q32 H schedule")
    base.prior.require(len(points) == len(switches) and period == PERIOD and
                       all(len(point) == SLOTS and all(type(radius) is int and radius >= 0 for radius in point)
                           for point in points),
                       "wrong physical radius or replica coverage")
    routes = tuple((point, offset) for point, site in zip(points, switches, strict=True) for offset in site.offsets)
    # Route on the full CKKS orbit first. Different rotations in the sum must
    # see the same physical destination before the replica maximum is taken.
    result = [0] * period
    for slot in range(SLOTS):
        radius = sum(point[(slot + offset) % SLOTS] for point, offset in routes)
        result[slot % period] = max(result[slot % period], radius)
    return tuple(result)


@cache
def _bias_radii():
    return tuple(_bias_radius(N, root) for root in residual._slot_roots(N))


def _point_radii(b, a, digit, scale):
    # B and A are already directed upper bounds in Q50. Undo centering for
    # both; the A component alone multiplies the secret. Round once upward
    # for each physical switch and destination, before adding routed uses.
    bias = _bias_radii()
    centered_and_digit = b + base.S * a + Q50 * digit
    points = {value: ceil((centered_and_digit + Q50 * (1 + base.S) * value) / scale)
              for value in set(bias)}
    return tuple(points[value] for value in bias)


@cache
def _fixed_point_radii():
    public = parameters.public_profile()
    _digit_cap(public)
    return _point_radii(CENTERED_CAP * Q50, CENTERED_CAP * Q50, KEY_CAP, public.scale(32))


def head_radii(replay):
    """Six immutable Q50 radius tuples, ordered by generated (prefix, head).

    Conditional on fixed centered P-tail caps at every B/A switch and the
    stated key coefficient and secret bounds. Generated fixture verdicts are
    independent of this sensitivity calculation.
    """
    point = _fixed_point_radii()
    return tuple(_fold_radii((point,) * len(switches), switches, PERIOD) for _, switches in _heads(replay))


def _automorphism(size, index):
    base.prior.require(type(size) is int and size >= 2 and size & (size - 1) == 0
                       and type(index) is int and index == _AUTOMORPHISM,
                       "wrong generated Q32 automorphism")
    # Destination coefficient i comes from exponent inv(index)*i mod 2N,
    # with a negacyclic sign when that exponent is in the upper half.
    inverse = pow(index, -1, 2 * size)
    return tuple((exponent % size, exponent >= size)
                 for exponent in (inverse * i % (2 * size) for i in range(size)))


def _after_automorphism(words, prime, mapping):
    return (prime - words[source] if negated and words[source] else words[source]
            for source, negated in mapping)


def _centered_tail(size, basis, component, stream, mapping, plan):
    # Components have separate seed streams; check labels before arithmetic.
    expected = ("B", "A")[stream % 2]
    base.prior.require(type(component) is str and component == expected and basis == lift.P_BASIS,
                       "wrong generated component or P basis order")
    towers = ((prime, _after_automorphism(tuple(words), prime, mapping))
              for prime, words in lift.synthetic_towers(643 + stream))
    coefficients = lift.coefficients(size, basis, towers)
    order, stages, error = plan
    real, imag = lift.transform(coefficients, order, stages)
    return lift.magnitude_bounds(max(r * r + i * i for r, i in zip(real, imag, strict=True)), error)


@dataclass(frozen=True)
class TailBound:
    prefix: int
    head: int
    site: int
    substep: int
    component: str
    lower_q50: int
    upper_q50: int

    @property
    def verdict(self):
        return lift.classify(self.lower_q50, self.upper_q50, CENTERED_CAP * Q50)


def generated_tails(replay):
    """Stream post-automorphism P-tail evidence, one synthetic component at a time."""
    return _generated_tails(_heads(replay))


def _generated_tails(heads):
    basis = lift.P_BASIS
    plan = lift.transform_plan(N, len(basis))
    mapping = _automorphism(N, _AUTOMORPHISM)
    stream = 0
    for head, switches in heads:
        for switch in switches:
            for component in ("B", "A"):
                lo, hi = _centered_tail(N, basis, component, stream, mapping, plan)
                yield TailBound(head.phase.prefix, head.index, switch.site, switch.substep, component, lo, hi)
                stream += 1


@dataclass(frozen=True)
class GeneratedRadii:
    """Synthetic-only SSA82 Q50 bounds ordered by (prefix, head), then slot."""

    per_switch: tuple[tuple[int, ...], ...]
    worst_global: tuple[tuple[int, ...], ...]
    tails: tuple[TailBound, ...]
    max_b_q50: int
    max_a_q50: int


def _checked_tails(heads, tails):
    stream = iter(tails)
    checked = []
    for head, switches in heads:
        for switch in switches:
            for component in ("B", "A"):
                bound = next(stream, None)
                label = (head.phase.prefix, head.index, switch.site, switch.substep, component)
                base.prior.require(type(bound) is TailBound, "missing or out-of-order Q32 tail coverage")
                # A producer can recycle a frozen dataclass through its
                # __dict__, even when next() only checks for EOF.
                detached = TailBound(getattr(bound, "prefix", None), getattr(bound, "head", None),
                                     getattr(bound, "site", None), getattr(bound, "substep", None),
                                     getattr(bound, "component", None), getattr(bound, "lower_q50", None),
                                     getattr(bound, "upper_q50", None))
                identity = (detached.prefix, detached.head, detached.site, detached.substep, detached.component)
                base.prior.require(base._same_replay_value(identity, label), "out-of-order Q32 tail coverage")
                base.prior.require(type(detached.lower_q50) is int and type(detached.upper_q50) is int
                                   and 0 <= detached.lower_q50 <= detached.upper_q50,
                                   "invalid directed Q32 tail enclosure")
                checked.append(detached)
    end = object()
    base.prior.require(next(stream, end) is end, "extra or duplicate Q32 tail coverage")
    return tuple(checked)


def _compose_generated(heads, tails, digit, scale):
    checked = _checked_tails(heads, tails)
    max_b = max(item.upper_q50 for item in checked[::2])
    max_a = max(item.upper_q50 for item in checked[1::2])
    global_point = _point_radii(max_b, max_a, digit, scale)
    per_switch, worst_global = [], []
    pairs = iter(zip(checked[::2], checked[1::2], strict=True))
    for _, switches in heads:
        points = tuple(_point_radii(b.upper_q50, a.upper_q50, digit, scale)
                       for b, a in (next(pairs) for _ in switches))
        per_switch.append(_fold_radii(points, switches, PERIOD))
        worst_global.append(_fold_radii((global_point,) * len(switches), switches, PERIOD))
    return GeneratedRadii(tuple(per_switch), tuple(worst_global), checked, max_b, max_a)


def generated_head_radii(replay):
    """Run the original unselected fixture streams once; publish after all 84 bounds.

    Use the per-switch result for generated composition and the worst-global
    result as a conservative control. Neither qualifies any live residue.
    """
    heads = _heads(replay)
    public = parameters.public_profile()
    return _compose_generated(heads, _generated_tails(heads), _digit_cap(public), public.scale(32))


def main():
    replay = base.generated_replay()
    peak = max(map(max, head_radii(replay)))
    print(f"Conditional Q32 H peak at SSA82, fixed C={CENTERED_CAP} (ceil in 1e-12): "
          f"{ceil(F(10**12 * peak, Q50))}", flush=True)
    counts = dict.fromkeys(("fit", "definite rejection", "unresolved refusal"), 0)
    generated = generated_head_radii(replay)
    for bound in generated.tails:
        counts[bound.verdict] += 1
        if bound.verdict != "fit":
            print(bound, bound.verdict, flush=True)
    print(f"Generated centered P tails (42 switches, both components): {counts}; "
          f"max Q50 B={generated.max_b_q50}, A={generated.max_a_q50}")
    for label, radii in (("per-switch", generated.per_switch), ("worst-global B/A", generated.worst_global)):
        print(f"Generated Q32 H {label} peaks at SSA82 by head (ceil in 1e-12): "
              f"{[ceil(F(10**12 * max(head), Q50)) for head in radii]}")
    print("Fixed-cap sensitivity and independently generated tails do not establish live backing or row bounds.")


if __name__ == "__main__":
    main()
