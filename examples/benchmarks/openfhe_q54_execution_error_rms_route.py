"""CPU-only fresh Q54 source sensitivity through generated post-bias V.

Run: PYTHONPATH=python python -B -m examples.benchmarks.openfhe_q54_execution_error_rms_route

The reference is the exact clear packed polynomial on the delayed-energy,
raw-baby schedule, including deterministic physical scale gains. Compare
V(x+e) with V(x) on that same route; the bias cancels. Source e is an
all-root complex disk in nominal A54 units, before the exact x64 doubles.
No periodicity, independence or distribution is assumed for e.
"""

import argparse
from dataclasses import dataclass
from fractions import Fraction as F
from itertools import zip_longest
from math import ceil, comb
from struct import unpack_from

import numpy as np

from examples.benchmarks import openfhe_q54_execution_error as base
from examples.benchmarks import openfhe_q54_execution_error_parameters as parameters
from examples.benchmarks import openfhe_q54_execution_error_prefix as directed
from examples.benchmarks import openfhe_q54_execution_error_qkv as qkv
from examples.benchmarks import openfhe_q54_execution_error_repack as repack
from examples.benchmarks import openfhe_q54_execution_error_residual as residual


U, require = base.upstream, base.prior.require
ORBIT, PERIOD = directed.ORBIT, directed.PERIOD
ROWS, WIDTH, BABIES = U.ROWS, U.TILE_WIDTH, 8
INPUT_GAIN, ENERGY_CUT = 64, 33
FRESH, V_GATE = F(1, 2**29), repack.PILOT
Y_UNITS, WEIGHT_UNITS = 16, 1024 * 128  # y=64*x; effective weight=V*gamma.


def _energy_route(graph):
    require(graph[:7] == tuple((0, i, i) for i in range(6)) + ((1, 6, 6),),
            "wrong Q54 source doubles or square")
    offsets = {7: (0,)}
    for ssa in range(8, ENERGY_CUT + 1):
        op, left, rhs = graph[ssa - 1]
        require(left in offsets, "wrong Q54 energy dependency")
        if op == 5:
            require(rhs in U.ROTATION_KEYS and rhs % ROWS == 0, "wrong Q54 energy rotation")
            offsets[ssa] = tuple((k + rhs) % ORBIT for k in offsets[left])
        else:
            require(op == 0 and rhs in offsets, "wrong Q54 energy add")
            offsets[ssa] = offsets[left] + offsets[rhs]
    require(offsets[ENERGY_CUT] == tuple(range(0, PERIOD, ROWS)),
            "expected 1024 distinct forward Q54 energy reads")
    return {rhs for op, _, rhs in graph[7:ENERGY_CUT] if op == 5}


def _check_orbit(rotations):
    roots = 2 * np.asarray(residual._slot_roots(base.N)) + 1
    order = 2 * base.N
    require((ROWS, WIDTH, PERIOD, ORBIT) == (4, 1024, 4096, 65536)
            and len(np.unique(np.r_[roots, order - roots])) == base.N,
            "wrong physical slot, replica or conjugate coverage")
    for step in rotations | {ROWS, ROWS * BABIES}:
        index = pow(5, step, order)
        require(np.array_equal(np.roll(roots, -step), roots * index % order),
                "wrong forward physical rotation")


def _poly_add(a, b):
    return tuple(x + y for x, y in zip_longest(a, b, fillvalue=F(0)))


def _poly_mul(a, b):
    coefficients = [F(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            coefficients[i + j] += x * y
    return tuple(coefficients)


def _alignment(public, source, target):
    if source == target:
        return F(1)
    return 1 + public.alignment_drift(source, target, public.scalar(source, target))


def _kernel(records, graph, rows, public):
    """Exact scalar polynomial in unscaled sum(y**2), factored out of y*gamma."""
    # The square's drop moves to SSA33. Additions and rotations commute with its
    # multiplicative gain; none of the omitted additive errors move with it.
    poly = {ENERGY_CUT: (53, (F(0), 1 + public.product_drift(54)))}
    for ssa in range(ENERGY_CUT + 1, 71):
        op, left, rhs = graph[ssa - 1]
        level, a = poly[left]
        if op in (0, 1):
            right_level, b = poly[rhs]
            target = min(level, right_level)
            a = tuple(x * _alignment(public, level, target) for x in a)
            b = tuple(x * _alignment(public, right_level, target) for x in b)
            if op == 0:
                result = _poly_add(a, b)
            else:
                result = tuple(x * (1 + public.product_drift(target)) for x in _poly_mul(a, b))
                target -= 1
        else:
            words = np.frombuffer(records[ssa - 1], "<f8", offset=6)
            if op == 2:
                require(words.size == 1, "wrong RMS scalar add")
            else:
                require(op in (3, 6) and words.size == PERIOD, "wrong RMS coefficient")
                block = words.reshape(WIDTH, ROWS)
                padding = 0 if ssa in (34, 35) else words[0]
                require(np.all(block[:, :rows] == words[0]) and np.all(block[:, rows:] == padding),
                        "RMS polynomial coefficient differs across active slots or padding")
            word = F(float(words[0]))
            target = level - (op == 3)
            result = (tuple(x * word * (1 + public.product_drift(level)) for x in a)
                      if op == 3 else _poly_add(a, (word,)))
        poly[ssa] = target, result

    level, result = poly[70]
    require(len(graph) == 72 and level == 47 and len(result) == 13
            and graph[70:] == ((1, 6, 70), (3, 71, 0)), "wrong RMS/gamma terminal")
    # The source y aligns to Q47 at SSA71. Raw babies rotate the gamma product
    # at Q46/degree 2, then each baby drops to Q45. With exact arithmetic the
    # same Q46 gain multiplies every baby, once, before the Q45 dense product
    # and final drop to Q44. Neither drop gain multiplies the post-drop bias.
    gain = _alignment(public, 54, 47)
    for towers in (47, 46, 45):
        gain *= 1 + public.product_drift(towers)
    return tuple(x * gain for x in result)


def _shift(poly, center):
    """Exact coefficients of h(center + z), also valid on complex disks."""
    powers = tuple(center**i for i in range(len(poly)))
    return tuple(sum(c * comb(i, j) * powers[i - j] for i, c in enumerate(poly) if i >= j)
                 for j in range(len(poly)))


def _dyadic_grid(values, units, limit):
    scaled = values * units
    require(np.all(np.abs(scaled) <= limit) and np.array_equal(scaled, np.rint(scaled)),
            "generated operands differ from the exact dyadic grid")
    return scaled.astype(np.int64)


@dataclass(frozen=True)
class Fixture:
    prefix: int
    rows: int
    source: np.ndarray  # Full orbit; y=64*x in 1/Y_UNITS.
    weights: np.ndarray  # Effective signed V*gamma, indexed in forward dense order.
    series: tuple[tuple[F, ...], ...]  # Taylor coefficients, one active row each.


def _projection_weights(table, rows, weights, bias, gamma):
    U._audit_qkv_wire(table, rows)
    words = np.frombuffer(table, "<f8")
    diagonals = words[:-2 * PERIOD].reshape(2, WIDTH, WIDTH, rows)[1]
    biases = words[-PERIOD:].reshape(WIDTH, ROWS)
    channels = np.arange(U.FEATURES) * 8 + 1
    key_channels = channels - 1
    padding = np.ones(WIDTH, dtype=bool)
    padding[np.r_[channels, key_channels]] = False
    selected = np.empty((rows, len(channels), WIDTH), dtype=np.int64)
    expected = np.zeros((len(channels), WIDTH))
    expected[:, :U.HIDDEN] = weights
    expected_bias = np.zeros((len(channels), ROWS))
    expected_bias[:, :rows] = bias[:, None]
    require(np.array_equal(biases[channels], expected_bias)
            and not biases[padding].any() and not biases[:, rows:].any(),
            "wrong V bias or tile padding")
    gamma_words = _dyadic_grid(gamma, 128, 144)
    for offset in range(WIDTH):
        # Descending giants rotate their accumulated terms by +8 features
        # per step. The plaintext is read before the giant shift; y is read
        # after both giant and baby shifts. Table repeats each logical period.
        giant, baby = divmod(offset, BABIES)
        wire = (channels + giant * BABIES) % WIDTH
        source = (wire + baby) % WIDTH
        routed = diagonals[offset, wire]
        clear = expected[np.arange(len(channels)), source]
        require(np.all(routed == clear[:, None])
                and not np.roll(diagonals[offset], -giant * BABIES, axis=0)[padding].any(),
                "wrong V dense route, weight or padding")
        for row in range(rows):
            selected[row, :, offset] = _dyadic_grid(routed[:, row], 1024, 16) * gamma_words[source, row]
    return selected


def _fixtures():
    # Audit the current provider and regenerate the working state each time.
    # Read-only array flags and frozen records cannot protect a shared cache.
    qkv._check_source(base._PROVIDER.read_text())
    staged, binding, skip = U._generated_composition_operands()
    candidate = U._checked_generated_candidate(staged, binding, skip)
    public = parameters.public_profile()
    weights, bias = staged[2][2]
    fixtures = []
    for (rows, prefix), (source, plan, table, *_) in zip(U.TWO_DECODE_SHAPES, candidate.phases, strict=True):
        records = U._audit_packed_wire(plan, "Q54 RMS fresh route")
        graph = tuple(unpack_from("<HHH", record) for record in records)
        _check_orbit(_energy_route(graph))
        expected = np.zeros((WIDTH, ROWS))
        expected[:U.HIDDEN, :rows] = staged[0][prefix - rows:prefix].T
        require(np.array_equal(source, expected.ravel()), "wrong generated clear input or padding")
        source = _dyadic_grid(np.tile(source, ORBIT // PERIOD), INPUT_GAIN * Y_UNITS, 16)
        gamma = np.frombuffer(records[-1], "<f8", offset=6).reshape(WIDTH, ROWS)
        expected[:U.HIDDEN, :rows] = staged[1][:, None]
        require(np.array_equal(gamma, expected), "wrong RMS gamma or its padding")
        coefficients = _kernel(records, graph, rows, public)
        series = tuple(_shift(coefficients, F(int(np.sum(source[row:PERIOD:ROWS]**2)), Y_UNITS**2))
                       for row in range(rows))
        selected = _projection_weights(table, rows, weights, bias, gamma)
        source.setflags(write=False)
        selected.setflags(write=False)
        fixtures.append(Fixture(prefix, rows, source, selected, series))
    return tuple(fixtures)


def _point(value):
    return U._outward_float(value, -1), U._outward_float(value, 1)


def _route(fixture, destination):
    """Read one physical orbit window and combine both paths by root ID."""
    require(type(destination) is int and 0 <= destination < ORBIT, "expected active physical V slot")
    row = destination % ROWS
    channel = destination % PERIOD // ROWS
    require(row < fixture.rows and channel % 8 == 1 and channel // 8 < U.FEATURES,
            "expected active physical V slot")
    slots = (destination + ROWS * np.arange(2 * WIDTH - 1)) % ORBIT
    y = fixture.source[slots]
    w = fixture.weights[row, channel // 8]
    # For offset k among the 2047 distinct roots, the sources of its energy
    # path are dense offsets j with 0 <= j < 1024 and j <= k < j+1024.
    # The grid bounds ensure products/prefix sums fit int64 and the dyadic
    # conversion to binary64 is exact, even after the factor 2*64.
    weighted = w * y[:WIDTH]
    prefix = np.r_[0, np.cumsum(weighted, dtype=np.int64)]
    k = np.arange(len(slots))
    covered = prefix[np.minimum(k + 1, WIDTH)] - prefix[np.maximum(k - WIDTH + 1, 0)]
    indirect = (2 * INPUT_GAIN * y * covered) / (WEIGHT_UNITS * Y_UNITS**2)
    direct = (INPUT_GAIN * np.pad(w, (0, WIDTH - 1))) / WEIGHT_UNITS
    h, slope, *_ = fixture.series[row]
    signed = U._plus(U._times(U._point(direct), _point(h)),
                     U._times(U._point(indirect), _point(slope)))
    return slots, signed, y, w, weighted


def _remainder_factors(series, fresh, y):
    # All 1024 forward windows have the same |clear y| sum, since only
    # clear values repeat. Complex e may differ at every physical root.
    dy = INPUT_GAIN * fresh
    q = WIDTH * dy**2
    delta = 2 * dy * F(int(np.sum(np.abs(y[:WIDTH]))), Y_UNITS) + q
    slope = abs(series[1])
    higher = sum(abs(c) * delta**i for i, c in enumerate(series[2:], 2))
    return slope * q + higher, dy * (slope * delta + higher)


def _remainder(factors, w, weighted):
    mass = F(int(np.sum(np.abs(weighted))), WEIGHT_UNITS * Y_UNITS)
    weights = F(int(np.sum(np.abs(w))), WEIGHT_UNITS)
    return mass * factors[0] + weights * factors[1]


def _sum_positive(values):
    # Directed pairwise reduction on 2047 entries (one exact zero pad).
    values = np.append(values, 0.)
    while values.size > 1:
        values = directed._sum(values[::2], values[1::2])
    return F(float(values[0]))


@dataclass(frozen=True)
class Phase:
    prefix: int
    active_roots: int
    l1: F
    l2: F
    linear: F
    remainder: F
    fresh: F

    @property
    def remaining_v_headroom(self):
        return V_GATE - self.fresh


def compare(fresh_radius=FRESH):
    """Bound fresh-only error at active V roots, in post-bias nominal A44 units."""
    fresh = F(base._snapshot_radius(fresh_radius, "expected exact nonnegative A54 source radius"))
    phases = []
    for fixture in _fixtures():
        l1_max = l2_squared = remainder = total = F(0)
        factors = tuple(_remainder_factors(series, fresh, fixture.source[row:PERIOD:ROWS])
                        for row, series in enumerate(fixture.series))
        # Translation by PERIOD permutes the full physical input window with
        # identical clear coefficients. Real coefficients also conjugate, so
        # norms cover both orbit halves. We never identify perturbations at
        # translated roots. Inactive V outputs are exact zero in this model.
        for channel in range(U.FEATURES):
            for row in range(fixture.rows):
                destination = ROWS * (8 * channel + 1) + row
                _, signed, _, w, weighted = _route(fixture, destination)
                magnitude = np.maximum(np.abs(signed[0]), np.abs(signed[1]))
                l1 = _sum_positive(magnitude)
                square = _sum_positive(directed._mul(magnitude, magnitude))
                rest = _remainder(factors[row], w, weighted)
                l1_max = max(l1, l1_max)
                l2_squared = max(square, l2_squared)
                remainder = max(rest, remainder)
                total = max(l1 * fresh + rest, total)
        count = 2 * (ORBIT // PERIOD) * U.FEATURES * fixture.rows
        phases.append(Phase(fixture.prefix, count, l1_max, U._sqrt_bounds(l2_squared)[1],
                            l1_max * fresh, remainder, total))
    return tuple(phases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-radius", type=F, default=FRESH)
    args = parser.parse_args()
    print(f"Fresh-only: |e| <= {args.source_radius} in pre-x64 A54 units; "
          f"selected V target {float(V_GATE):g} in post-bias A44 units.")
    for phase in compare(args.source_radius):
        norms = tuple(ceil(value * 10**9) for value in (phase.l1, phase.l2))
        scaled_norms = tuple(ceil(value * 10**9 / INPUT_GAIN) for value in (phase.l1, phase.l2))
        charges = tuple(ceil(value * 10**18) for value in (phase.linear, phase.remainder, phase.fresh))
        slack = -ceil(-phase.remaining_v_headroom * 10**18)
        print(f"prefix {phase.prefix}: {phase.active_roots} active V roots incl. conjugates; "
              f"L1/L2 <= {norms}e-9 per A54 source unit, {scaled_norms}e-9 per x64 unit; "
              f"linear/remainder/fresh total <= {charges}e-18; "
              f"V headroom after fresh >= {slack}e-18.")
    print("The deterministic charge uses L1 only. L2 describes sensitivity; no sampler or independence claim.")
    print("Exact masked V padding stays zero; perturbations on source padding are included.")
    print("Separate obligations: packed/scalar encoding and clear approximation or scale-baseline bias; "
          "key switches, relinearization, rescale/alignment rounding and no-wrap; "
          "KV repack, resident cache, and all downstream error.")


if __name__ == "__main__":
    main()
