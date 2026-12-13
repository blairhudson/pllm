"""Directed first-order drop sensitivity for delayed input RMS, SSA33–71.

Uses the exact pinned generated clear inputs and wire constants. An event
inserts a normalized additive error at its output or on one operand edge.
The reference sets all gains to one; signed physical scale drift is recorded
separately for later residual analysis. No finite-error, remainder, plaintext
encoding, ingress, no-wrap or native qualification follows from this pilot.
"""

from dataclasses import dataclass, fields
from fractions import Fraction as F
from functools import cache
from hashlib import sha256
from math import ceil
from struct import unpack_from

import numpy as np

from examples.benchmarks import openfhe_q54_execution_error_energy as energy


U, require = energy.U, energy.require
CUT, OUTPUT = 33, 71
UNIT = 4_398_000_000_000
LIMIT = 18.75  # Exact binary64 dyadic; immutable.
STAGE = "input_norm"
PRODUCTS = (
    33, 34, 36, 37, 38, 40, 41, 42, 43, 44, 45, 46, 47, 48,
    49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 71,
)
ALIGNMENTS = (
    (39, "left", 36, 51, 50), (40, "left", 35, 52, 51),
    (44, "left", 37, 51, 50), (52, "left", 42, 50, 49),
    (60, "left", 39, 50, 49), (62, "left", 61, 49, 48),
    (66, "left", 65, 48, 47), (71, "left", 6, 54, 47),
)


@dataclass(frozen=True)
class Drop:
    """One degree-two to degree-one division on an ordered Q prefix.

    For an operand event, source names the degree-one operand's input basis;
    integer scaling raises its degree before any trims or the division.
    Physical and metadata scales are predivision; target_scale is post-reset.
    """

    stage: str
    phase: tuple[int, int]  # (rows, prefix)
    ssa: int
    edge: str  # output, left, or right
    source_ssa: int
    source: int
    divisor_towers: int
    prime: int
    target: int
    trim: tuple[int, ...]  # Primes removed without division, in removal order.
    scalar: int | None
    physical: F
    metadata: F
    divided_metadata: F
    target_scale: F
    drift: F

    @property
    def identity(self):
        return self.stage, self.phase, self.ssa, self.edge, self.source_ssa


def _copy_fraction(value):
    # Rebuild from integer limbs; never borrow an object from the public profile.
    return F(value.numerator, value.denominator)


def _drop(public, phase, ssa, edge, operand, source, target):
    divisor = target + 1
    prime = public.q[divisor - 1][0]
    scale = public.scale(target)
    active = public.scale(source)
    metadata = public.big(source)
    if edge == "output":
        require(source == divisor and operand == ssa, "product drop cannot trim an operand")
        scalar = None
        physical = active**2
        drift = public.product_drift(source)
    else:
        scalar = public.scalar(source, target)
        physical = active * scalar
        drift = public.alignment_drift(source, target, scalar)
    trim = tuple(public.q[n - 1][0] for n in range(source, divisor, -1))
    divided = energy.binary64(metadata / prime)
    require(drift == physical / (prime * scale) - 1, "wrong physical scale gain")
    require(edge != "output" or divided == scale, "wrong product metadata after division")
    # Alignment replaces divided metadata with the other operand's scale.
    return Drop(STAGE, phase, ssa, edge, operand, source, divisor, prime, target,
                trim, scalar, *map(_copy_fraction, (physical, metadata, divided, scale, drift)))


def _event_schedule(phase, records, public):
    states = energy._states(records, public, (CUT,))
    require(records[70] == (1, 6, 70) and records[71] == (3, OUTPUT, 0),
            "wrong pre-gamma RMS boundary")
    before, after = states[CUT]
    initial = _drop(public, phase, CUT, "output", CUT, before.towers, after.towers)
    require((before.degree, before.physical, before.nominal) == (2, initial.physical, initial.metadata)
            and after == energy.Level(53, 1, initial.target_scale, initial.target_scale),
            "wrong delayed RMS energy drop state")
    drops = [initial]
    for ssa in range(CUT + 1, OUTPUT + 1):
        op, left, rhs = records[ssa - 1]
        require(op in (0, 1, 2, 3, 6), "nonlocal op in RMS sensitivity interval")
        inputs = tuple(states[i][1] for i in energy._dependencies(records[ssa - 1]))
        target = min(state.towers for state in inputs)
        require(all(state.degree == 1 and state.physical == state.nominal == public.scale(state.towers)
                    for state in inputs), "noncanonical RMS operands")
        for edge, index, state in zip(("left", "right"), (left, rhs), inputs):
            if state.towers > target:
                drops.append(_drop(public, phase, ssa, edge, index, state.towers, target))
        if op in (1, 3):
            before, after = states[ssa]
            event = _drop(public, phase, ssa, "output", ssa, target, target - 1)
            require((before.towers, before.degree, before.physical, before.nominal)
                    == (event.divisor_towers, 2, event.physical, event.metadata)
                    and after == energy.Level(target - 1, 1, event.target_scale, event.target_scale),
                    "wrong product level, degree or scale")
            drops.append(event)
    require(tuple(e.ssa for e in drops if e.edge == "output") == PRODUCTS
            and tuple((e.ssa, e.edge, e.source_ssa, e.source, e.target)
                      for e in drops if e.edge != "output") == ALIGNMENTS,
            "RMS drop inventory differs")
    return tuple(drops)


@dataclass(frozen=True)
class Graph:
    phase: tuple[int, int]
    records: tuple
    coefficients: dict
    leaves: dict
    fanout: dict
    events: tuple[Drop, ...]


def _fanout(records):
    uses = {ssa: [] for ssa in (6, *range(CUT, OUTPUT + 1))}
    for ssa in range(CUT + 1, OUTPUT + 1):
        for edge, source in zip(("left", "right"), energy._dependencies(records[ssa - 1])):
            require(source in uses and source < ssa, "RMS window dependency escaped cut")
            uses[source].append((ssa, edge))
    require(all(uses[ssa] for ssa in uses if ssa != OUTPUT), "dead branch in RMS window")
    return {ssa: tuple(edges) for ssa, edges in uses.items()}


def _pinned_inputs():
    # Provider source is live evidence, even when generated input bytes are warm.
    energy._check_provider()
    return _cached_inputs()


@cache
def _cached_inputs():
    # Cache only value data. Graphs, arrays and Fraction-bearing ledgers are
    # rebuilt before each replay and are never shared across calls.
    candidate = U._checked_generated_candidate(*U._generated_composition_operands())
    phases = []
    for index, ((rows, prefix, records, points), (source, plan, *_)) in enumerate(zip(
            energy._generated(), candidate.phases, strict=True)):
        source_bytes, plan_bytes = source.tobytes(), bytes(plan)
        require((rows, prefix) == U.TWO_DECODE_SHAPES[index]
                and sha256(plan_bytes).hexdigest() == energy.PLAN_PINS[index]
                and sha256(source_bytes).hexdigest() == energy.INPUT_PINS[index],
                "wrong pinned RMS phase")
        wire = tuple(map(bytes, U._audit_packed_wire(plan_bytes, "Q54 RMS events")))
        require(tuple(unpack_from("<HHH", r) for r in wire) == records, "RMS event wire differs")
        cut = points[CUT].square_sum
        # Root order comes from the energy replay, including conjugate mates.
        # With no rotation after the cut, the clear boxes/Jacobians repeat
        # exactly on all sixteen physical replicas; input impulses need not.
        require(np.array_equal(cut, np.tile(cut[:U.SLOTS], energy.ORBIT // U.SLOTS)),
                "RMS energy cut replicas differ")
        phases.append(((rows, prefix), wire, source_bytes, cut[:U.SLOTS].astype("<i8").tobytes()))
    return tuple(phases)


def _graph(pinned, public):
    phase, wire, source, cut = pinned
    records = tuple(unpack_from("<HHH", raw) for raw in wire)
    coeffs = {}
    for ssa, raw in enumerate(wire[CUT:OUTPUT], CUT + 1):
        if records[ssa - 1][0] in (2, 3, 6):
            coeff = np.frombuffer(raw, "<f8", offset=6)
            require(coeff.size in (1, U.SLOTS) and np.isfinite(coeff).all(), "wrong RMS constant extent")
            coeffs[ssa] = coeff
    leaves = {6: np.frombuffer(source, "<f8") * 64, CUT: np.frombuffer(cut, "<i8") / 256}
    return Graph(phase, records, coeffs, leaves, _fanout(records), _event_schedule(phase, records, public))


def _graphs():
    public = energy.parameters.public_profile()
    return tuple(_graph(pinned, public) for pinned in _pinned_inputs())


def _clear(graph):
    values = {ssa: U._point(value) for ssa, value in graph.leaves.items()}
    for ssa in range(CUT + 1, OUTPUT + 1):
        op, left, rhs = graph.records[ssa - 1]
        a = values[left]
        b = values[rhs] if op in (0, 1) else U._point(graph.coefficients[ssa])
        values[ssa] = (U._times if op in (1, 3) else U._plus)(a, b)
    return values


def _reverse(graph, values):
    """Signed outward intervals; node adjoints accumulate every fanout edge."""
    one = U._point(np.ones(U.SLOTS))
    adjoints = {OUTPUT: one}
    edges = {}
    for ssa in range(OUTPUT, CUT, -1):
        op, left, rhs = graph.records[ssa - 1]
        for edge, source in zip(("left", "right"), energy._dependencies(graph.records[ssa - 1])):
            local = one
            if op == 1:
                local = values[rhs if edge == "left" else left]
            elif op == 3:
                local = U._point(graph.coefficients[ssa])
            gain = U._times(adjoints[ssa], local)
            edges[ssa, edge] = gain
            adjoints[source] = U._plus(adjoints[source], gain) if source in adjoints else gain
    require(set(adjoints) == set(graph.fanout)
            and len(edges) == sum(map(len, graph.fanout.values())), "RMS reverse fanout differs")
    return tuple(adjoints[e.ssa] if e.edge == "output" else edges[e.ssa, e.edge] for e in graph.events)


@dataclass(frozen=True)
class Sensitivity:
    event: Drop
    derivative: tuple[np.ndarray, np.ndarray]  # Signed, one clear period.
    row_max: tuple[F, ...]
    active_feature_padding_max: tuple[F, ...]


@dataclass(frozen=True)
class Phase:
    shape: tuple[int, int]
    sensitivities: tuple[Sensitivity, ...]
    row_bound: tuple[F, ...]
    active_feature_padding: tuple[F, ...]


def _same_field(value, expected):
    """Compare only exact primitive types, without caller equality or coercion."""
    if type(value) is not type(expected):
        return False
    if type(expected) is tuple:
        return len(value) == len(expected) and all(_same_field(a, b) for a, b in zip(value, expected, strict=True))
    if type(expected) is F:
        return (_same_field(getattr(value, "numerator", None), expected.numerator)
                and _same_field(getattr(value, "denominator", None), expected.denominator))
    return type(expected) in (int, str, type(None)) and value == expected


def _same_event(value, expected):
    missing = object()
    return type(value) is Drop and all(_same_field(getattr(value, field.name, missing), getattr(expected, field.name))
                                       for field in fields(Drop))


def replay(phase, *, events=None):
    """Verify an optional ordered ledger, then evaluate same-root sensitivities."""
    pinned = next((case for case in _pinned_inputs() if _same_field(phase, case[0])), None)
    require(pinned is not None, "unknown RMS event phase")
    graph = _graph(pinned, energy.parameters.public_profile())
    if events is not None:
        require(type(events) is tuple and len(events) == len(graph.events)
                and all(_same_event(event, expected) for event, expected in zip(events, graph.events, strict=True)),
                "RMS ordered event ledger differs")
    derivatives = _reverse(graph, _clear(graph))
    rows, _ = graph.phase
    sensitivities = []
    for event, derivative in zip(graph.events, derivatives, strict=True):
        require(np.isfinite(derivative).all(), "nonfinite RMS derivative")
        for endpoint in derivative:
            endpoint.setflags(write=False)
        mag = np.maximum(abs(derivative[0]), abs(derivative[1])).reshape(-1, U.ROWS)
        maxima = tuple(map(F, mag.max(axis=0)))
        padding = tuple(map(F, mag[U.HIDDEN:, :rows].max(axis=0)))
        sensitivities.append(Sensitivity(event, derivative, maxima, padding))

    def bound(row, region):
        return sum(getattr(site, region)[row] * UNIT / site.event.target_scale for site in sensitivities)

    bounds = tuple(bound(row, "row_max") for row in range(U.ROWS))
    require(max(bounds[:rows]) <= LIMIT, "RMS active derivative pilot exceeds 18.75")
    return Phase(graph.phase, tuple(sensitivities), bounds,
                 tuple(bound(row, "active_feature_padding_max") for row in range(rows)))


def main():
    print("Delayed input RMS SSA33–71, first-order clear sensitivity; 26 output drops + 8 operand drops.")
    print("Physical scale drift recorded separately; gamma, fresh error and actual remainders excluded.")
    def upper(values):
        units = (ceil(v * 10**12) for v in values)
        return tuple(f"{whole}.{frac:012d}" for whole, frac in (divmod(n, 10**12) for n in units))

    phases = tuple(map(replay, U.TWO_DECODE_SHAPES))
    for phase in phases:
        rows, prefix = phase.shape
        print(f"prefix {prefix}: active {upper(phase.row_bound[:rows])}; "
              f"inactive rows {upper(phase.row_bound[rows:])}; "
              f"active-row feature padding {upper(phase.active_feature_padding)}")
    ordered = tuple(site.event for site in phases[0].sensitivities)
    sites = " ".join(f"{e.ssa}:{e.edge}/Q{e.divisor_towers}" for e in ordered)
    print(f"Ordered sites per phase (SSA:edge/divisor basis): {sites}")
    for e in ordered[-2:]:
        print(f"SSA{e.ssa} {e.edge} from SSA{e.source_ssa}: Q{e.source} → Q{e.divisor_towers}"
              f" / {e.prime} → Q{e.target}; drift {e.drift}")


if __name__ == "__main__":
    main()
