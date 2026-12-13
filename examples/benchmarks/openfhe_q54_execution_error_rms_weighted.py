"""Check synthetic post-scalar c0 and c1 limbs for the Q54 delayed RMS joint bound.

Run with PYTHONPATH=python and OPENBLAS_NUM_THREADS=1:
    python -B -m examples.benchmarks.openfhe_q54_execution_error_rms_weighted

The independent component sup gates cover all odd roots. The additional c1
weighted gate covers every active physical V destination and its conjugate.
Inputs are canonical coefficient-domain residues after scalar alignment and
before centered division. No actual evaluator, secret, or native fit is asserted.
"""

from dataclasses import dataclass
from fractions import Fraction as F
from math import isqrt
from random import Random

import numpy as np

from examples.benchmarks import openfhe_q54_execution_error_reciprocal as reciprocal
from examples.benchmarks import openfhe_q54_execution_error_residual as roots
from examples.benchmarks import openfhe_q54_execution_error_rms_events as events
from examples.benchmarks import openfhe_q54_execution_error_rms_joint as joint
from examples.benchmarks import openfhe_q54_execution_error_rms_route as route


U, require = joint.U, joint.require
N, ORBIT, ROWS, PERIOD = 131072, 65536, 4, 4096
ROOT_CAP, WEIGHTED_CAP = 500, 36
STAGE = "post-scalar predivision"
C0_SEED_OFFSET = 2**32
lift = reciprocal.directed


@dataclass(frozen=True)
class Site:
    phase: tuple[int, int]
    ordinal: int
    event: events.Drop
    prime: int
    stage: str
    component: int
    residues: tuple[int, ...]


def _geometry(rows):
    staged, binding, skip = U._generated_composition_operands()
    U._checked_generated_candidate(staged, binding, skip)
    v, gamma = staged[2][2][0], staged[1]
    require(v.shape == (U.FEATURES, U.HIDDEN) and gamma.shape == (U.HIDDEN,)
            and (N, ORBIT, ROWS, PERIOD) == (joint.qkv.N, joint.qkv.ORBIT, joint.qkv.ROWS, joint.qkv.PERIOD)
            and route.WEIGHT_UNITS == 2**17 and (ROOT_CAP, WEIGHTED_CAP) == (joint.qkv.CAP, joint.WEIGHTED_R1),
            "wrong Q54 weighted RMS contract")
    h = abs(route._dyadic_grid(v, 1024, 16) * route._dyadic_grid(gamma, 128, 144))
    destinations = tuple(replica + ROWS * (8 * feature + 1) + row
                         for replica in range(0, ORBIT, PERIOD)
                         for feature in range(U.FEATURES) for row in range(rows))
    supports = np.stack([joint.physical_support(slot, rows) for slot in destinations])
    logical = supports % PERIOD // ROWS
    feature = np.asarray(destinations) % PERIOD // (8 * ROWS)
    require(supports.shape == (rows * 1024, 896) and np.all((0 <= supports) & (supports < ORBIT))
            and np.all(np.sort(logical, axis=1) == np.arange(U.HIDDEN)), "wrong weighted V support")
    return destinations, supports, h[feature[:, None], logical] / route.WEIGHT_UNITS


def _centered_roots(residues, prime, slots):
    # Same post-alignment centering and directed Q50 plan as the reciprocal
    # experiment, with h=1 because these words are already post-scalar.
    require(type(residues) is tuple and len(residues) == N
            and all(type(word) is int and 0 <= word < prime for word in residues),
            "noncanonical weighted RMS residue or limb extent")
    words = [(word if 2 * word < prime else word - prime) * lift.S // prime for word in residues]
    order, stages, error = reciprocal._directed_plan(N)
    real, imag = lift.transform(words, order, stages)
    lower, upper = [], []
    for root in slots:
        mate = N - 1 - root
        # The exact magnitudes are conjugate for real coefficients; their
        # directed approximations can differ, so take both before rounding.
        square = max(real[root]**2 + imag[root]**2, real[mate]**2 + imag[mate]**2)
        lo, hi = lift.magnitude_bounds(square, error)
        lower.append(lo)
        upper.append(hi)
    return lower, upper


def _weighted_squared(words, supports, weights, *, upper):
    # Conversion followed by one ULP outward encloses each exact Q50 word.
    # For each nonnegative row, the first product's rounding contributes
    # twice when squared, plus one rounding for the square and at most 895
    # for additions on any summation path. All nonzero intermediates are
    # normal binary64: the minimum nonzero exact squared product is 2^-134.
    # With u=2^-53, (1±u)^898 is enclosed by 1±2^-42, even after reciprocation.
    # Apply that guard and round the final product outward as well.
    direction = np.inf if upper else -np.inf
    magnitudes = np.asarray(words, dtype=np.float64) / lift.S
    np.nextafter(magnitudes, direction, out=magnitudes, where=magnitudes != 0)
    products = magnitudes[supports] * weights
    sums = (products * products).sum(axis=1)
    bound = np.nextafter(sums * (1 + (1 if upper else -1) * 2.0**-42), direction)
    index = int(bound.argmax())
    return F(max(0., float(bound[index]))), index


@dataclass(frozen=True)
class RootBound:
    root_lower: F
    root_upper: F

    @property
    def passes(self):
        return self.root_upper <= joint.C0


@dataclass(frozen=True)
class Bound(RootBound):
    weighted_lower_squared: F
    weighted_upper_squared: F
    peak_destination: int

    @property
    def passes(self):
        return self.root_upper <= ROOT_CAP and self.weighted_upper_squared <= WEIGHTED_CAP**2


@dataclass(frozen=True)
class DropBound:
    c0: RootBound
    c1: Bound

    @property
    def passes(self):
        return self.c0.passes and self.c1.passes


def _c0_bound(site, slots):
    lower, upper = _centered_roots(site.residues, site.prime, slots)
    return RootBound(F(max(lower), lift.S), F(max(upper), lift.S))


def _bound(site, slots, geometry):
    destinations, supports, weights = geometry
    lower, upper = _centered_roots(site.residues, site.prime, slots)
    lo, _ = _weighted_squared(lower, supports, weights, upper=False)
    hi, index = _weighted_squared(upper, supports, weights, upper=True)
    return Bound(F(max(lower), lift.S), F(max(upper), lift.S), lo, hi, destinations[index])


def _check_phase(graph, inputs, slots, geometry):
    require(graph.phase in joint.SHAPES and len(graph.events) == joint.SITES
            and len({e.identity for e in graph.events}) == joint.SITES, "wrong weighted RMS event inventory")
    ledger = []
    inputs = iter(inputs)
    end = object()

    def take(ordinal, expected, component):
        site = next(inputs, end)
        require(type(site) is Site
                and events._same_field(site.phase, graph.phase)
                and events._same_field(site.ordinal, ordinal)
                and events._same_field(site.prime, expected.prime)
                and events._same_field(site.stage, STAGE)
                and events._same_field(site.component, component)
                and events._same_event(site.event, expected), "wrong weighted RMS site binding")
        return site

    for ordinal, expected in enumerate(graph.events):
        c0 = _c0_bound(take(ordinal, expected, 0), slots)
        c1 = _bound(take(ordinal, expected, 1), slots, geometry)
        ledger.append(DropBound(c0, c1))
    require(next(inputs, end) is end, "wrong weighted RMS site binding")
    return tuple(ledger)


def check_phase(phase, inputs):
    """Check one exact phase ledger: c0 then c1 at each ordered drop."""
    joint.qkv._check_source(joint.qkv.base._PROVIDER.read_text())
    graph = next((g for g in events._graphs() if events._same_field(phase, g.phase)), None)
    require(graph is not None, "unknown weighted RMS phase")
    slots = roots._slot_roots(N)
    return _check_phase(graph, inputs, slots, _geometry(graph.phase[0]))


def _site(graph, ordinal, words, *, component=1):
    event = graph.events[ordinal]
    return Site(graph.phase, ordinal, event, event.prime, STAGE, component, words)


def _pilot_component(graph, ordinal, component):
    event = graph.events[ordinal]
    rng = Random(54 + 6 * event.ssa + ordinal + (C0_SEED_OFFSET if component == 0 else 0))
    prime = event.prime
    scalar = 1 if event.scalar is None else event.scalar
    # The seeded draw proposes a pre-scalar word. The checked input is
    # the canonical word after alignment, at the event's divisor prime.
    words = tuple(rng.randrange(prime) * scalar % prime for _ in range(N))
    return _site(graph, ordinal, words, component=component)


def _pilot(graph):
    for ordinal in range(len(graph.events)):
        for component in (0, 1):
            yield _pilot_component(graph, ordinal, component)


def _concentrated(prime, slots, destination, supports, weights):
    support, h = supports[destination], weights[destination]
    strongest = np.argsort(-h, kind="stable")[:24]
    indexes = np.asarray(slots)[support[strongest]]
    samples = np.zeros(N)
    samples[indexes] = samples[N - 1 - indexes] = 490
    # Floating point proposes coefficients; the same directed checker audits
    # the rounded canonical residues, with no accuracy claim about this FFT.
    coeffs = (np.fft.fft(samples) * np.exp(-1j * np.pi * np.arange(N) / N)).real / N
    return tuple(round(float(v) * prime) % prime for v in coeffs)


def _ceil_milli_root(square):
    scaled = square * 10**6
    root = isqrt(scaled.numerator // scaled.denominator)
    return root + (root**2 < scaled)


def main():
    joint.qkv._check_source(joint.qkv.base._PROVIDER.read_text())
    graphs = events._graphs()
    require(tuple(g.phase for g in graphs) == joint.SHAPES, "wrong weighted RMS phase coverage")
    slots = roots._slot_roots(N)
    for graph in graphs:
        geometry = _geometry(graph.phase[0])
        bounds = _check_phase(graph, _pilot(graph), slots, geometry)
        index = max(range(len(bounds)), key=lambda k: bounds[k].c1.weighted_upper_squared)
        peak = bounds[index].c1
        require(all(b.passes for b in bounds), "synthetic weighted RMS pilot exceeded a gate")
        c0 = _ceil_milli_root(max(b.c0.root_upper for b in bounds)**2)
        c1 = _ceil_milli_root(max(b.c1.root_upper for b in bounds)**2)
        print(f"phase {graph.phase}, {len(bounds)} c0/c1 pairs, {N} odd roots per limb, "
              f"{len(geometry[0])} V destinations plus mates: c0/c1 sup <= {c0}/{c1}e-3, "
              f"c1 weighted L2 <= {_ceil_milli_root(peak.weighted_upper_squared)}e-3 "
              f"(SSA{graph.events[index].ssa}, ordinal {index}, slot {peak.peak_destination})", flush=True)
        if graph.phase == joint.SHAPES[0]:
            destinations, supports, weights = geometry
            prime = graph.events[0].prime
            require(graph.events[0].ssa == 33, "wrong weighted RMS control event")
            concentrated = _concentrated(prime, slots, destinations.index(1348), supports, weights)
            high_weight = _bound(_site(graph, 0, concentrated), slots, geometry)
            wave = tuple(w % prime for w in reciprocal._centered_wave(prime, N))
            high_root = _bound(_site(graph, 0, wave), slots, geometry)
            require(high_weight.root_upper < 491 and high_weight.weighted_lower_squared > 40**2
                    and high_root.root_lower > 655 and high_root.weighted_upper_squared < 10**2,
                    "weighted RMS controls do not discriminate the two gates")
            for name, bound in (("concentrated", high_weight), ("centered wave", high_root)):
                print(f"{name}: root sup [{float(bound.root_lower):.3f}, {float(bound.root_upper):.3f}], "
                      f"weighted L2 <= {_ceil_milli_root(bound.weighted_upper_squared)}e-3", flush=True)
            wave_c0 = _c0_bound(_site(graph, 0, wave, component=0), slots)
            control = DropBound(wave_c0, bounds[0].c1)
            require(wave_c0.root_lower > 655 and control.c1.passes and not control.passes,
                    "c0 wave must refuse with passing c1")
            print("c0 wave: root sup > 655, refused with passing c1", flush=True)
    print("Synthetic c0/c1 only; evaluator provenance, actual secret bounds and live fit remain open.")


if __name__ == "__main__":
    main()
