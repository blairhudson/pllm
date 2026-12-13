"""Directed finite error for the pinned delayed input RMS and raw gamma babies.

Run with PYTHONPATH=python and one BLAS thread:
    python -B -m examples.benchmarks.openfhe_q54_execution_error_rms_residual

All quantities are complex-disk radii in normalized slot units. The reference
is the pinned exact clear wire, with unit physical gains. T encloses the
whole error; b encloses the difference after subtracting the signed fresh
linear response and the signed clear response to each of 34 drop remainders.
No independence, periodicity of errors, or real-only perturbations assumed.
For the V projection, also bound the difference between that fresh linear
response and the finite, gain-bearing fresh-only route.
"""

from dataclasses import dataclass
from fractions import Fraction as F
from math import ceil, prod

import numpy as np

from examples.benchmarks import openfhe_q54_execution_error_energy as energy
from examples.benchmarks import openfhe_q54_execution_error_prefix as directed
from examples.benchmarks import openfhe_q54_execution_error_qkv as qkv
from examples.benchmarks import openfhe_q54_execution_error_rms_events as events
from examples.benchmarks import openfhe_q54_execution_error_rms_route as route


U, require, wrap = energy.U, energy.require, energy.wrap
ORBIT, PERIOD, ROWS = energy.ORBIT, energy.PERIOD, energy.ROWS
CUT, OUTPUT = events.CUT, events.OUTPUT
FRESH, CAP, GAMMA_ENCODING = energy.FRESH, energy.CAP, F(1, 2**29)
C0, SECRET = energy.N // 2, energy.base.S
REMAINDER = C0 + SECRET * CAP
PRE_GAMMA_PILOT, GAMMA_PILOT = F("9.26e-6"), F("12e-6")
V_RESERVE = F("0.006e-6")
_add, _mul, _upper = directed._sum, directed._mul, directed._bound
_DY, _DE = "fresh y", "fresh energy"


def _lift(values):
    return np.tile(np.broadcast_to(values, (PERIOD,)), ORBIT // PERIOD)


def _mag(box):
    return np.maximum(abs(box[0]), abs(box[1]))


def _difference(a, b):
    return U._plus(a, (-b[1], -b[0]))


@dataclass(frozen=True)
class Disk:
    clear: tuple  # Directed real interval; one clear period or scalar.
    linear: dict  # Signed interval Jacobians, keyed by shared injection identity.
    b: np.ndarray  # Full physical orbit (or scalar broadcast), including padding.


def _merge(left, right):
    merged = left.copy()
    for key, slope in right.items():
        merged[key] = U._plus(merged[key], slope) if key in merged else slope
    return merged


def _product(x, y, tx, ty):
    # Multiplying x+dx by y+dy leaves dx*dy after the two clear-linear terms.
    # In particular tx*ty includes drop/fresh, encoding/input, and drop/drop.
    b = _add(_add(_mul(_lift(_mag(x.clear)), y.b), _mul(_lift(_mag(y.clear)), x.b)), _mul(tx, ty))
    left = {key: U._times(slope, y.clear) for key, slope in x.linear.items()}
    right = {key: U._times(x.clear, slope) for key, slope in y.linear.items()}
    return Disk(U._times(x.clear, y.clear), _merge(left, right), b)


def _addition(x, y):
    return Disk(U._plus(x.clear, y.clear), _merge(x.linear, y.linear), _add(x.b, y.b))


def _with_debt(disk, debt):
    return Disk(disk.clear, disk.linear, _add(disk.b, debt))


class Replay:
    def __init__(self, graph, public, terminal):
        self.prefix = graph.phase[1]
        self.public = public
        self.q, p = (tuple(m for m, _ in basis) for basis in (public.q, public.p))
        self.moduli = {n: prod(self.q[:n]) for n in range(45, 55)}
        self.switch = {n: wrap._switch_numerator(self.q[:n], p) for n in self.moduli}
        self.events = {(e.ssa, e.edge): e for e in graph.events}
        self.drop_radius = {key: F(REMAINDER) / e.target_scale for key, e in self.events.items()}
        self.y = graph.leaves[6]
        self.other_y = terminal.abs_sum[:PERIOD] / 16 - abs(self.y)
        self.dy = 64 * FRESH
        self.trace = []

    def linear_parts(self, disk):
        direct = disk.linear.get(_DY, U._point(0.))
        energy_slope = disk.linear.get(_DE, U._point(0.))
        fresh = self.fresh_linear(direct, energy_slope)
        drops = np.zeros(PERIOD)
        # Sum in the audited event order, independent of dictionary/hash order.
        for key, radius in self.drop_radius.items():
            if key in disk.linear:
                drops = _add(drops, _mul(_mag(disk.linear[key]), _upper(radius)))
        return _lift(fresh), _lift(drops)

    def fresh_linear(self, direct, energy_slope):
        # The local y perturbation is also the offset-zero term of the
        # 1024-root energy impulse. Combine it before taking absolute values.
        local = U._plus(direct, U._times(energy_slope, U._point(2 * self.y)))
        return _mul(_upper(self.dy), _add(_mag(local), _mul(_mag(energy_slope), 2 * self.other_y)))

    def fresh_reference_gap(self, disk, graph, wire, gain):
        rows, _ = graph.phase
        # The signed V route's kernel includes gamma-drop and dense-drop gains;
        # remove them to compare both fresh responses in SSA71's A46 units.
        kernel = tuple(c / gain for c in route._kernel(wire, graph.records, rows, self.public))
        direct = np.zeros(PERIOD)
        slope = np.zeros(PERIOD)
        remainder = np.zeros(PERIOD)
        for row in range(rows):
            lanes = slice(row, None, ROWS)
            center = F(float(graph.leaves[CUT][row]))
            series = route._shift(kernel, center)
            direct[lanes] = float(series[0])
            slope[lanes] = float(series[1])
            source = (self.y[lanes] * route.Y_UNITS).astype(np.int64)
            scaled_y, nonlinear = route._remainder_factors(series, FRESH, source)
            remainder[lanes] = _add(_mul(abs(self.y[lanes]), _upper(scaled_y)), _upper(nonlinear))
        # Bracket exact rational coefficients rounded to nearest binary64.
        direct = np.nextafter(direct, -np.inf), np.nextafter(direct, np.inf)
        slope = np.nextafter(slope, -np.inf), np.nextafter(slope, np.inf)
        delta_direct = _difference(direct, disk.linear[_DY])
        delta_slope = _difference(U._times(U._point(self.y), slope), disk.linear[_DE])
        return _lift(_add(self.fresh_linear(delta_direct, delta_slope), remainder))

    def total(self, disk):
        fresh, drops = self.linear_parts(disk)
        return _add(_add(fresh, drops), disk.b)

    def check(self, ssa, label, towers, scale, clear, error):
        self.trace.append(wrap._strict_check(self.prefix, None, ssa, label, towers, self.moduli[towers],
                                             scale, _maximum(clear), _maximum(error)))

    def apply_drop(self, disk, event):
        key = event.ssa, event.edge
        clear, error = _mag(disk.clear), self.total(disk)
        # Scalar multiplication for operand alignment precedes any prime trim.
        for n in range(event.source, event.divisor_towers, -1):
            self.check(event.ssa, f"{event.edge} alignment trim", n, event.physical, clear, error)
        self.check(event.ssa, f"{event.edge} predivision", event.divisor_towers, event.physical,
                   clear, _add(error, _upper(self.drop_radius[key] / (1 + event.drift))))
        drift = _mul(_upper(abs(event.drift)), _add(_lift(clear), error))
        out = Disk(disk.clear, disk.linear | {key: U._point(1.)}, _add(disk.b, drift))
        self.check(event.ssa, f"{event.edge} reset", event.target, event.target_scale, clear, self.total(out))
        return out

    def start(self, graph, points):
        a54 = self.public.scale(54)
        for ssa in range(7):
            factor = 2**ssa
            self.check(ssa, "fresh/doubles", 54, a54, abs(self.y / (64 // factor)), _upper(factor * FRESH))
        bias = points[CUT].bias_sum
        require(np.any(bias) and points[CUT].uses == 1681, "wrong delayed energy switch charges")
        digits = self.switch[54] - 20 * energy.N * (1 + SECRET)
        for ssa in range(energy.SQUARE, CUT + 1):
            point = points[ssa]
            clear = point.square_sum / 256
            fresh = _mul(_upper(2 * self.dy), point.abs_sum / 16)
            quadratic = _upper(point.count * self.dy**2)
            if ssa == energy.SQUARE:
                self.check(ssa, "square before relinearization", 54, a54**2, clear, _add(fresh, quadratic))
            switches = _add(_upper((point.count * self.switch[54]
                                    + point.uses * (digits + (1 + SECRET) * CAP)) / a54**2),
                            _mul(_upper(F(1 + SECRET) / a54**2), point.bias_sum))
            b = _add(quadratic, switches)
            self.check(ssa, "raw energy", 54, a54**2, clear, _add(fresh, b))
        y = Disk(U._point(graph.leaves[6]), {_DY: U._point(1.)}, np.zeros(ORBIT))
        cut = Disk(U._point(graph.leaves[CUT]), {_DE: U._point(1.)}, b)
        return {6: y, CUT: self.apply_drop(cut, self.events[CUT, "output"])}

    def step(self, graph, ssa, states, values):
        op, left, rhs = graph.records[ssa - 1]
        x = values[left]
        if (ssa, "left") in self.events:
            x = self.apply_drop(x, self.events[ssa, "left"])
        before, after = states[ssa]
        if op in (0, 1):
            y = values[rhs]
            if (ssa, "right") in self.events:
                y = self.apply_drop(y, self.events[ssa, "right"])
        else:
            require(op in (2, 3, 6), "unexpected packed RMS operation")
            radius = F(8 if ssa in (34, 35) else 2) / self.public.scale(before.towers)
            y = Disk(U._point(graph.coefficients[ssa]), {}, np.asarray(_upper(radius)))
        if op in (1, 3):
            out = _product(x, y, self.total(x), self.total(y))
            if op == 1:
                self.check(ssa, "product before relinearization", before.towers, before.physical,
                           _mag(out.clear), self.total(out))
                out = _with_debt(out, _upper(self.switch[before.towers] / before.physical))
            return self.apply_drop(out, self.events[ssa, "output"])
        out = _addition(x, y)
        self.check(ssa, "addition", after.towers, after.physical, _mag(out.clear), self.total(out))
        return out

    def gamma(self, disk, total, gamma):
        # Q46/degree 2 is the ingress used by the raw-baby QKV comparison.
        raw = self.public.scale(46)**2
        clear = _lift(_mag(U._times(disk.clear, U._point(gamma))))
        encoding = _mul(_upper(GAMMA_ENCODING), _add(_lift(_mag(disk.clear)), total))
        error = _add(_mul(_lift(abs(gamma)), total), encoding)
        self.check(72, "raw gamma product", 46, raw, clear, error)
        digits = self.switch[46] - 20 * energy.N * (1 + SECRET)
        switch = _add(_upper((digits + (1 + SECRET) * CAP) / raw),
                      _mul(_upper(F(1 + SECRET) / raw), np.asarray(energy.routed._bias_radii())))
        gain = self.public.product_drift(46)
        radius = F(REMAINDER) / self.public.scale(45)
        baby = error
        raw_max, reset_max = F(0), F(0)
        for i in range(qkv.BABIES):
            if i:
                clear = np.roll(clear, -ROWS)
                baby = _add(np.roll(baby, -ROWS), switch)
                self.check(72, f"raw baby {i}", 46, raw, clear, baby)
            raw_max = max(raw_max, _maximum(baby))
            self.check(72, f"baby {i} predivision", 46, raw, clear, _add(baby, _upper(radius / (1 + gain))))
            reset = directed._drift(clear, baby, gain, _upper(radius))
            self.check(72, f"baby {i} reset", 45, self.public.scale(45), clear, reset)
            reset_max = max(reset_max, _maximum(reset))
        return error, encoding, raw_max, reset_max


def _maximum(array):
    return F(float(np.max(array)))


@dataclass(frozen=True)
class Region:
    fresh_linear: F
    drop_linear: F
    b71: F
    t71: F
    gamma_input: F
    gamma_encoding: F
    gamma_t: F


@dataclass(frozen=True)
class Phase:
    shape: tuple[int, int]
    active: Region
    feature_padding: Region
    inactive_rows: Region | None
    gamma_raw_babies: F
    gamma_reset_babies: F
    weight_gamma_mass: F
    projected_b71: F
    trace: tuple[wrap.Check, ...]


def _phase(graph, points, wire, gamma, mass, public):
    replay = Replay(graph, public, points[CUT])
    states = energy._states(graph.records, public, (CUT,))
    values = replay.start(graph, points)
    for ssa in range(CUT + 1, OUTPUT + 1):
        values[ssa] = replay.step(graph, ssa, states, values)
    end = values[OUTPUT]
    fresh, drops = replay.linear_parts(end)
    total = replay.total(end)
    gamma_t, gamma_encoding, raw, reset = replay.gamma(end, total, gamma)
    roots = np.arange(ORBIT) % PERIOD
    rows = graph.phase[0]
    row_active = roots % ROWS < rows
    feature_active = roots // ROWS < U.HIDDEN
    extent = _add(_lift(_mag(end.clear)), total)

    def region(mask):
        return Region(*(_maximum(v[mask]) for v in (fresh, drops, end.b, total, extent, gamma_encoding, gamma_t)))

    active = region(row_active & feature_active)
    padding = region(row_active & ~feature_active)
    inactive = None if rows == ROWS else region(~row_active)
    # The raw-baby gamma and final dense drops multiply this clear weight
    # projection once each. Other V budget terms are outside this projection.
    gain = (1 + public.product_drift(46)) * (1 + public.product_drift(45))
    rebased = _add(end.b, replay.fresh_reference_gap(end, graph, wire, gain))
    projected = _maximum(rebased[row_active & feature_active]) * mass * gain
    return Phase(graph.phase, active, padding, inactive, raw, reset, mass, projected, tuple(replay.trace))


def replay():
    """Rebuild from pinned inputs and return directed upper bounds."""
    qkv._check_source(energy.base._PROVIDER.read_text())
    qkv._check_arm(qkv.RAW)
    staged, binding, skip = U._generated_composition_operands()
    candidate = U._checked_generated_candidate(staged, binding, skip)
    public = energy.parameters.public_profile()
    weights, bias = staged[2][2]
    phases = []
    for graph, (rows, prefix, records, points), (_, norm, table, *_) in zip(
            events._graphs(), energy._generated(), candidate.phases, strict=True):
        require(graph.phase == (rows, prefix) and graph.records == records, "RMS phase binding differs")
        wire = U._audit_packed_wire(norm, "Q54 finite RMS")
        route._check_orbit(route._energy_route(records))
        gamma = np.frombuffer(wire[-1], "<f8", offset=6)
        expected = np.zeros((route.WIDTH, ROWS))
        expected[:U.HIDDEN, :rows] = staged[1][:, None]
        require(np.array_equal(gamma, expected.ravel()), "wrong RMS gamma or padding")
        projected = route._projection_weights(table, rows, weights, bias, gamma.reshape(-1, ROWS))
        mass = F(int(np.abs(projected).sum(axis=2).max()), route.WEIGHT_UNITS)
        phases.append(_phase(graph, points, wire, gamma, mass, public))
    return tuple(phases)


def main():
    print("Pinned delayed Q54 input RMS, CPU-only; centered wrap of decrypted polynomials.")
    print(f"All-root complex disks: pre-x64 fresh and gamma encoding {FRESH}; c1 <= {CAP}, "
          f"c0 <= {C0}, secret <= {SECRET}, HYBRID key coefficients <=39 and centered rotation B/A <= {CAP}.")
    print("65536 physical slots and their conjugate mates, 16 clear replicas, no shared errors across replicas assumed.")
    print("RMS plaintext encoding <=8/A at SSA34–35, <=2/A thereafter; physical gains charged on full values.")
    print("Radii rounded upward in exact 1e-15 slot units: nominal A46 at SSA71, physical A46^2 at raw gamma, "
          "and nominal A45 after each baby drop.")

    def units(value):
        return ceil(value * 10**15)

    for phase in replay():
        _, prefix = phase.shape
        for label, region in (("active", phase.active), ("feature padding", phase.feature_padding),
                              ("inactive rows", phase.inactive_rows)):
            if region is not None:
                values = (region.fresh_linear, region.drop_linear, region.b71, region.t71,
                          region.gamma_encoding, region.gamma_t)
                print(f"prefix {prefix} {label}: {tuple(map(units, values))} "
                      "(fresh-linear, 34-drop linear, b71, T71, gamma-encoding, raw gamma T)")
        all_regions = (phase.active, phase.feature_padding, phase.inactive_rows)
        t71 = max(r.t71 for r in all_regions if r is not None)
        gamma_input = max(r.gamma_input for r in all_regions if r is not None)
        print(f"  |gamma input| <= {units(gamma_input)}; "
              f"raw/reset baby T <= {units(phase.gamma_raw_babies)}/{units(phase.gamma_reset_babies)}; "
              f"rebased projected b71 <= {units(phase.projected_b71)} (mass {phase.weight_gamma_mass}); "
              f"{len(phase.trace)} wrap checks, min {min(c.headroom for c in phase.trace)} bits.")
        print(f"  pilots: T71 <= {PRE_GAMMA_PILOT}: {t71 <= PRE_GAMMA_PILOT}; "
              f"raw gamma T <= {GAMMA_PILOT}: {phase.gamma_raw_babies <= GAMMA_PILOT}; "
              f"V residual reserve {V_RESERVE}: {phase.projected_b71 <= V_RESERVE}.")
    print("V projection covers pre-gamma residual only; fresh, linear drops, gamma encoding, "
          "QKV errors and downstream budgets remain separate.")


if __name__ == "__main__":
    main()
