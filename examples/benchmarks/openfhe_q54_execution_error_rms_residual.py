"""Directed finite error for delayed, generated refined and bound K4 input RMS.

Run with PYTHONPATH=python and one BLAS thread:
    python -B -m examples.benchmarks.openfhe_q54_execution_error_rms_residual
    python -B -m examples.benchmarks.openfhe_q54_execution_error_rms_residual --refined
    python -B -m examples.benchmarks.openfhe_q54_execution_error_rms_residual --refined --rms-rescale 4

All quantities are complex-disk radii in normalized slot units. The reference
is the exact packed clear circuit, with unit physical gains. T encloses the
whole error; b encloses the difference after subtracting the signed fresh
linear response and the signed clear response to each drop remainder
(34 delayed, 55 refined).
No independence, periodicity of errors, or real-only perturbations assumed.
Only the delayed V projection also bounds the difference between that fresh
linear response and the finite, gain-bearing fresh-only route.
"""

import argparse
from dataclasses import astuple, dataclass
from fractions import Fraction as F
from math import ceil, prod
from struct import unpack_from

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


def _negate(box):
    return -box[1], -box[0]


def _difference(a, b):
    return U._plus(a, _negate(b))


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
        self.gamma_ssa = graph.output + 1
        self.public = public
        self.q, p = (tuple(m for m, _ in basis) for basis in (public.q, public.p))
        self.moduli = {n: prod(self.q[:n]) for n in range(45, 55)}
        self.switch = {n: wrap._switch_numerator(self.q[:n], p) for n in self.moduli}
        self.events = {(e.ssa, e.edge): e for e in graph.events}
        self.drop_radius = {key: F(REMAINDER) / e.target_scale for key, e in self.events.items()}
        # Energy still squares SSA6. Recover its full x64 value from the
        # exact power-of-two direct leaf (SSA4 at K4), before correlation.
        self.y = graph.leaves[graph.direct_ssa] * graph.rms_rescale
        self.other_y = terminal.other_abs_upper(self.y)
        self.dy = 64 * FRESH
        self.trace = []
        self.applied = []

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
        self.applied.append(key)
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
            clear = point.square_endpoint(1)
            fresh = _mul(_upper(2 * self.dy), point.abs_upper())
            if fresh.size == PERIOD:
                fresh = _lift(fresh)
            quadratic = _upper(point.count * self.dy**2)
            if ssa == energy.SQUARE:
                self.check(ssa, "square before relinearization", 54, a54**2, clear, _add(fresh, quadratic))
            switches = _add(_upper((point.count * self.switch[54]
                                    + point.uses * (digits + (1 + SECRET) * CAP)) / a54**2),
                            _mul(_upper(F(1 + SECRET) / a54**2), point.bias_sum))
            b = _add(quadratic, switches)
            self.check(ssa, "raw energy", 54, a54**2, clear, _add(fresh, b))
        direct = graph.direct_ssa
        # _DY names the full SSA6 fresh impulse, also present in the energy
        # tangent. Only its direct path has the 1/K factor.
        y = Disk(graph.leaf_box(direct), {_DY: U._point(1. / graph.rms_rescale)}, np.zeros(ORBIT))
        cut = Disk(graph.leaf_box(CUT), {_DE: U._point(1.)}, b)
        return {direct: y, CUT: self.apply_drop(cut, self.events[CUT, "output"])}

    def step(self, graph, ssa, states, values):
        op, left, rhs = graph.records[ssa - 1]
        x = values[left]
        if (ssa, "left") in self.events:
            x = self.apply_drop(x, self.events[ssa, "left"])
        before, after = states[ssa]
        if op == 4:
            # Exact negation acts on both endpoints and every signed slope;
            # disk radii are unsigned and require no new debt.
            out = Disk(_negate(x.clear), {key: _negate(slope) for key, slope in x.linear.items()}, x.b)
            self.check(ssa, "negation", after.towers, after.physical, _mag(out.clear), self.total(out))
            return out
        if op in (0, 1):
            y = values[rhs]
            if (ssa, "right") in self.events:
                y = self.apply_drop(y, self.events[ssa, "right"])
        else:
            require(op in (2, 3, 6), "unexpected packed RMS operation")
            # Hypothesized encoding radius at operand scale, even for products
            # whose predivision ciphertext already has degree two.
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

    def run(self, graph, points, states):
        values = self.start(graph, points)
        retire = {}
        for owner, users in graph.fanout.items():
            if users:
                retire.setdefault(users[-1][0], []).append(owner)
        for ssa in range(CUT + 1, graph.output + 1):
            values[ssa] = self.step(graph, ssa, states, values)
            for owner in retire.get(ssa, ()):
                del values[owner]
        require(tuple(self.applied) == tuple((e.ssa, e.edge) for e in graph.events),
                "finite RMS ordered drops differ")
        return values[graph.output]

    def gamma(self, disk, total, gamma):
        # Q46/degree 2 is the ingress used by the raw-baby QKV comparison.
        ssa = self.gamma_ssa
        raw = self.public.scale(46)**2
        clear = _lift(_mag(U._times(disk.clear, U._point(gamma))))
        encoding = _mul(_upper(GAMMA_ENCODING), _add(_lift(_mag(disk.clear)), total))
        error = _add(_mul(_lift(abs(gamma)), total), encoding)
        self.check(ssa, "raw gamma product", 46, raw, clear, error)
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
                self.check(ssa, f"raw baby {i}", 46, raw, clear, baby)
            raw_max = max(raw_max, _maximum(baby))
            self.check(ssa, f"baby {i} predivision", 46, raw, clear, _add(baby, _upper(radius / (1 + gain))))
            reset = directed._drift(clear, baby, gain, _upper(radius))
            self.check(ssa, f"baby {i} reset", 45, self.public.scale(45), clear, reset)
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


@dataclass(frozen=True)
class RefinedRegion:
    fresh_linear: F
    drop_linear: F
    b100: F
    t100: F
    gamma_input: F
    gamma_encoding: F
    gamma_t: F


@dataclass(frozen=True)
class RescaledRegion:
    fresh_linear: F
    drop_linear: F
    b101: F
    t101: F
    gamma_input: F
    gamma_encoding: F
    gamma_t: F


@dataclass(frozen=True)
class RefinedPhase:
    shape: tuple[int, int]
    active: RefinedRegion | RescaledRegion
    feature_padding: RefinedRegion | RescaledRegion
    inactive_rows: RefinedRegion | RescaledRegion | None
    gamma_raw_babies: F
    gamma_reset_babies: F
    trace: tuple[wrap.Check, ...]


def _finite(graph, points, gamma, public, region_type, *, on_gamma=None):
    states = energy._states(graph.records, public, (CUT,))
    # The final record's postdrop state is counterfactual: projection takes the
    # raw product, and each rotated baby is reset independently.
    scale = public.scale(46)
    require(graph.records[-1] == (3, graph.output, 0)
            and states[graph.output][1] == energy.Level(46, 1, scale, scale)
            and states[-1][0] == energy.Level(46, 2, scale**2, public.big(46)),
            "wrong finite RMS raw gamma handoff")
    replay = Replay(graph, public, points[CUT])
    end = replay.run(graph, points, states)
    fresh, drops = replay.linear_parts(end)
    total = _add(_add(fresh, drops), end.b)
    gamma_t, gamma_encoding, raw, reset = replay.gamma(end, total, gamma)
    roots = np.arange(ORBIT) % PERIOD
    rows = graph.phase[0]
    row_active = roots % ROWS < rows
    feature_active = roots // ROWS < U.HIDDEN
    extent = _add(_lift(_mag(end.clear)), total)

    def region(mask):
        return region_type(*(_maximum(v[mask])
                             for v in (fresh, drops, end.b, total, extent, gamma_encoding, gamma_t)))

    active_mask = row_active & feature_active
    active = region(active_mask)
    padding = region(row_active & ~feature_active)
    inactive = None if rows == ROWS else region(~row_active)
    if on_gamma is not None:
        on_gamma(gamma_t)
    return replay, end, active_mask, (active, padding, inactive), raw, reset


def _phase(graph, points, wire, gamma, mass, public):
    replay, end, active_mask, regions, raw, reset = _finite(graph, points, gamma, public, Region)
    # The raw-baby gamma and final dense drops multiply this clear weight
    # projection once each. Other V budget terms are outside this projection.
    gain = (1 + public.product_drift(46)) * (1 + public.product_drift(45))
    rebased = _add(end.b, replay.fresh_reference_gap(end, graph, wire, gain))
    projected = _maximum(rebased[active_mask]) * mass * gain
    return Phase(graph.phase, *regions, raw, reset, mass, projected, tuple(replay.trace))


def _packed_gamma(wire, rows, weights):
    gamma = np.frombuffer(wire[-1], "<f8", offset=6)
    expected = np.zeros((route.WIDTH, ROWS))
    expected[:U.HIDDEN, :rows] = weights[:, None]
    require(np.array_equal(gamma, expected.ravel()), "wrong RMS gamma or padding")
    return gamma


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
        gamma = _packed_gamma(wire, rows, staged[1])
        projected = route._projection_weights(table, rows, weights, bias, gamma.reshape(-1, ROWS))
        mass = F(int(np.abs(projected).sum(axis=2).max()), route.WEIGHT_UNITS)
        phases.append(_phase(graph, points, wire, gamma, mass, public))
    return tuple(phases)


def refined_replay(*, rms_rescale=1):
    """Return generated refined finite envelopes for K1 or explicit K4."""
    variant = events._refined_variant(rms_rescale)
    qkv._check_source(energy.base._PROVIDER.read_text())
    qkv._check_arm(qkv.RAW)
    candidate, weights = events._generated_refined(**variant)
    graphs = events._refined_graphs(candidate, weights, **variant)
    public = energy.parameters.public_profile()
    direct, output = events._refined_cut(rms_rescale)
    region_type = RefinedRegion if rms_rescale == 1 else RescaledRegion
    phases = []
    for graph, (rows, prefix, records, points), (_, norm, *_) in zip(
            graphs, energy._generated(), candidate.phases, strict=True):
        # Only the delayed energy prefix is shared. All later states, drops
        # and coefficients belong to the pinned refined wire.
        require(graph.phase == (rows, prefix) and graph.records[:CUT] == records[:CUT]
                and np.array_equal(_lift(graph.leaves[CUT]), points[CUT].square_sum / 256),
                "refined finite RMS energy binding differs")
        require((graph.rms_rescale, graph.direct_ssa, graph.output) == (rms_rescale, direct, output)
                and graph.records[output - 1][:2] == (1, direct),
                "refined finite RMS direct or pre-gamma cut differs")
        wire = U._audit_packed_wire(norm, "Q54 refined finite RMS")
        gamma = _packed_gamma(wire, rows, weights)
        replay, _, _, regions, raw, reset = _finite(graph, points, gamma, public, region_type)
        phases.append(RefinedPhase(graph.phase, *regions, raw, reset, tuple(replay.trace)))
    return tuple(phases)


def _bound_k4_replay(candidate, gamma, *, check_work=None, on_gamma=None):
    """Return conditional CPU envelopes for a bound generated or descriptor K4.

    The caller supplies a stable candidate from the trusted operand binder.
    The source and gamma are small local snapshots; the finite reference is
    the exact packed polynomial, and all physical error caps are hypotheses.
    An optional trusted consumer receives (rows, prefix, clear box, table,
    raw gamma error) in phase order. Consume the arrays within the call.
    """
    require(type(gamma) is np.ndarray and gamma.shape == (U.HIDDEN,)
            and gamma.dtype == np.dtype("<f4") and np.isfinite(gamma).all(), "wrong bound RMS gamma")
    gamma = gamma.copy()
    embeddings = candidate.embeddings
    require(type(embeddings) is np.ndarray and embeddings.shape == (len(U.POSITIONS), U.HIDDEN)
            and embeddings.dtype == np.dtype("<f4") and np.isfinite(embeddings).all(),
            "wrong bound RMS embeddings")
    embeddings = embeddings.copy()
    public = energy.parameters.public_profile()
    qkv._check_arm(qkv.RAW)
    descriptor_k4 = candidate.wire.startswith(U._RESCALED_RMS_DESCRIPTOR_CLEAR)
    audits = events._refined_preflight(candidate, gamma, rms_rescale=4, check_work=check_work,
                                       descriptor_k4=descriptor_k4)
    require(tuple(audit.shape for audit in audits) == U.TWO_DECODE_SHAPES, "wrong bound RMS phase order")
    inputs = []
    for audit, (source, plan, table, *_) in zip(audits, candidate.phases, strict=True):
        rows, prefix = audit.shape
        require(type(source) is np.ndarray and source.shape == (PERIOD,) and source.dtype == np.dtype("<f8"),
                "wrong bound RMS packed source extent or dtype")
        source = source.copy()
        expected = U.pack_rows(embeddings[prefix - rows:prefix])
        require(np.array_equal(source.view("<u8"), expected.view("<u8")), "wrong bound RMS source or padding")
        inputs.append((audit, source, plan, table))

    phases = []
    for audit, source, plan, table in inputs:
        if check_work is not None:
            check_work()
        phases.append(_bound_k4_phase(audit, source, plan, table, gamma, public,
                                      on_gamma=on_gamma, check_work=check_work))
    return tuple(phases)


def _bound_k4_phase(audit, source, plan, table, gamma, public, *, on_gamma, check_work):
    rows, prefix = audit.shape
    wire = U._audit_packed_wire(plan, "Q54 bound K4 finite RMS")
    packed_gamma = _packed_gamma(wire, rows, gamma)
    records = tuple(unpack_from("<HHH", record) for record in wire)
    points = energy._bound_points(records, source, rows)
    graph = events._bound_k4_graph(audit, wire, source, points, public)

    def screen(gamma_t):
        if check_work is not None:
            check_work()
        # The packed clear product has unit gains; QKV starts from the raw
        # physical owner of that same product, before any baby switch/reset.
        box, _, _ = U._program(plan, (U._point(source),), (U.Q,), U.RMS_TOWERS, rows=rows)
        require(type(box) is tuple and len(box) == 2
                and all(type(endpoint) is np.ndarray and endpoint.dtype == np.float64 for endpoint in box),
                "wrong bound K4 clear gamma box")
        U._check_semantic_box(box, "bound K4 clear gamma")
        # The tail's semantic row check uses a different layout. The bound
        # gamma payload pins this phase's zero feature and row padding.
        zero_lanes = packed_gamma == 0
        require(all(not endpoint[zero_lanes].any() for endpoint in box), "nonzero bound K4 clear gamma padding")
        require(type(gamma_t) is np.ndarray and gamma_t.shape == (ORBIT,) and gamma_t.dtype == np.float64
                and np.isfinite(gamma_t).all() and np.all(gamma_t >= 0), "wrong bound K4 raw gamma radius")
        if check_work is not None:
            check_work()
        on_gamma(rows, prefix, box, table, gamma_t)

    replay, _, _, regions, raw, reset = _finite(
        graph, points, packed_gamma, public, RescaledRegion, on_gamma=screen if on_gamma is not None else None,
    )
    return RefinedPhase(graph.phase, *regions, raw, reset, tuple(replay.trace))


def _units(value):
    return ceil(value * 10**15)


def _refined_main(*, rms_rescale=1):
    direct, output = events._refined_cut(rms_rescale)
    print(f"Generated refined Q54 input RMS K{rms_rescale}, CPU-only; centered wrap of decrypted polynomials.")
    print(f"Hypotheses: all-root complex disks, pre-x64 fresh <= {FRESH}, gamma encoding <= {GAMMA_ENCODING}; "
          f"c1 <= {CAP}, c0 <= {C0}, secret <= {SECRET}, HYBRID key coefficients <=39, "
          f"centered rotation B/A <= {CAP}.")
    print("Hypotheses: RMS plaintext encoding <=8/A at SSA34–35 and <=2/A thereafter at operand scale.")
    print("65536 physical slots and conjugate mates, 16 clear replicas; no independence or periodicity of errors assumed.")
    print(f"Energy uses full x64 at SSA6; only direct leaf SSA{direct} and its fresh impulse use 1/{rms_rescale}.")
    print(f"Upper bounds rounded up in 1e-15 slot units: nominal A46 at SSA{output}, "
          f"physical A46^2 at raw gamma SSA{output + 1}, "
          "and nominal A45 after each of eight baby drops.")
    for phase in refined_replay(rms_rescale=rms_rescale):
        _, prefix = phase.shape
        for label, region in (("active", phase.active), ("feature padding", phase.feature_padding),
                              ("inactive rows", phase.inactive_rows)):
            if region is not None:
                print(f"prefix {prefix} {label}: {tuple(map(_units, astuple(region)))} "
                      f"(fresh-linear, 55-drop linear, b{output}, T{output}, |gamma input|, gamma-encoding, raw gamma T)")
        print(f"  raw/reset baby T <= {_units(phase.gamma_raw_babies)}/{_units(phase.gamma_reset_babies)}; "
              f"{len(phase.trace)} wrap checks, min {min(c.headroom for c in phase.trace)} bits.")
    print("Conditional finite envelope only; no refined V rebase, native qualification or pilot adoption.")


def main():
    print("Pinned delayed Q54 input RMS, CPU-only; centered wrap of decrypted polynomials.")
    print(f"All-root complex disks: pre-x64 fresh and gamma encoding {FRESH}; c1 <= {CAP}, "
          f"c0 <= {C0}, secret <= {SECRET}, HYBRID key coefficients <=39 and centered rotation B/A <= {CAP}.")
    print("65536 physical slots and their conjugate mates, 16 clear replicas, no shared errors across replicas assumed.")
    print("RMS plaintext encoding <=8/A at SSA34–35, <=2/A thereafter; physical gains charged on full values.")
    print("Radii rounded upward in exact 1e-15 slot units: nominal A46 at SSA71, physical A46^2 at raw gamma, "
          "and nominal A45 after each baby drop.")

    for phase in replay():
        _, prefix = phase.shape
        for label, region in (("active", phase.active), ("feature padding", phase.feature_padding),
                              ("inactive rows", phase.inactive_rows)):
            if region is not None:
                values = (region.fresh_linear, region.drop_linear, region.b71, region.t71,
                          region.gamma_encoding, region.gamma_t)
                print(f"prefix {prefix} {label}: {tuple(map(_units, values))} "
                      "(fresh-linear, 34-drop linear, b71, T71, gamma-encoding, raw gamma T)")
        all_regions = (phase.active, phase.feature_padding, phase.inactive_rows)
        t71 = max(r.t71 for r in all_regions if r is not None)
        gamma_input = max(r.gamma_input for r in all_regions if r is not None)
        print(f"  |gamma input| <= {_units(gamma_input)}; "
              f"raw/reset baby T <= {_units(phase.gamma_raw_babies)}/{_units(phase.gamma_reset_babies)}; "
              f"rebased projected b71 <= {_units(phase.projected_b71)} (mass {phase.weight_gamma_mass}); "
              f"{len(phase.trace)} wrap checks, min {min(c.headroom for c in phase.trace)} bits.")
        print(f"  pilots: T71 <= {PRE_GAMMA_PILOT}: {t71 <= PRE_GAMMA_PILOT}; "
              f"raw gamma T <= {GAMMA_PILOT}: {phase.gamma_raw_babies <= GAMMA_PILOT}; "
              f"V residual reserve {V_RESERVE}: {phase.projected_b71 <= V_RESERVE}.")
    print("V projection covers pre-gamma residual only; fresh, linear drops, gamma encoding, "
          "QKV errors and downstream budgets remain separate.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refined", action="store_true", help="replay the generated refined RMS wire")
    parser.add_argument("--rms-rescale", type=int, choices=(1, 4), default=1,
                        help="generated refined RMS rescale (K4 implies --refined)")
    args = parser.parse_args()
    if args.refined or args.rms_rescale != 1:
        _refined_main(rms_rescale=args.rms_rescale)
    else:
        main()
