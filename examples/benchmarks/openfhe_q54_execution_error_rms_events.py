"""Directed first-order drop sensitivity for delayed input RMS, SSA33–71.

Uses the exact pinned generated clear inputs and wire constants. An event
inserts a normalized additive error at its output or on one operand edge.
The reference sets all gains to one; signed physical scale drift is recorded
separately for later residual analysis. No finite-error, remainder, plaintext
encoding, ingress, no-wrap or native qualification follows from this pilot.

The separate generated refined replay extends those first-order clear
sensitivities through SSA100 (K1) or SSA101 (K4), without inheriting the
legacy pilot limit.
"""

from dataclasses import dataclass, fields
from fractions import Fraction as F
from functools import cache
from hashlib import sha256
from math import ceil
from struct import unpack_from

import numpy as np

from examples.benchmarks import openfhe_q54_execution_error_energy as energy
from examples.benchmarks.openfhe_packed_schedule import packed_records
from examples.benchmarks import openfhe_six_row_comparison as comparison


U, require = energy.U, energy.require
CUT, OUTPUT = 33, 71
_REFINED_OUTPUT = 100
_RESCALED_OUTPUT = 101
# Generated SSA34–100 records, including packed coefficient words and padding.
_REFINED_SUFFIX_PINS = (
    "1bb1db46f1bd735fbd8a27d1dbb119b7c1e0aa3edd2a48c4d78e7333dd5bdf74",
    "6b8a8bd098d297e92ce05ea0681e424faef01fc4ca254d735a86d1e40f078b00",
    "6b8a8bd098d297e92ce05ea0681e424faef01fc4ca254d735a86d1e40f078b00",
)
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


def _check_drop_transition(event, source, target, public):
    """Reconcile the event with independent packed-state replay before and after it."""
    output = event.edge == "output"
    require(source.degree == (2 if output else 1) and target.degree == 1
            and (event.source, event.divisor_towers, event.target) == (source.towers, target.towers + 1, target.towers),
            "wrong RMS drop degree or basis")
    require(event.scalar is None if output else type(event.scalar) is int and event.scalar > 0,
            "wrong RMS drop scalar")
    trimmed = public.q[event.divisor_towers:source.towers]
    require(event.trim == tuple(prime for prime, _ in reversed(trimmed))
            and event.prime == public.q[target.towers][0], "wrong RMS drop trim or prime")
    physical = source.physical if output else source.physical * event.scalar
    metadata = source.nominal if output else public.big(source.towers)
    require((event.physical, event.metadata) == (physical, metadata), "wrong RMS predivision physical or metadata scale")
    require(event.divided_metadata == energy.binary64(metadata / event.prime)
            and (not output or event.divided_metadata == target.nominal),
            "wrong RMS divided metadata")
    require(event.target_scale == target.nominal == target.physical
            and event.drift == physical / (event.prime * target.physical) - 1,
            "wrong RMS reset or signed physical drift")


def _refined_cut(rms_rescale):
    require(type(rms_rescale) is int and rms_rescale in (1, 4), "unknown refined RMS rescale")
    return (6, _REFINED_OUTPUT) if rms_rescale == 1 else (4, _RESCALED_OUTPUT)


def _event_schedule(phase, records, public, *, refined=False, rms_rescale=1):
    require(refined or rms_rescale == 1, "RMS rescale requires the refined wire")
    direct, output = _refined_cut(rms_rescale) if refined else (6, OUTPUT)
    require(len(records) == output + 1 and records[output - 1][:2] == (1, direct)
            and records[output] == (3, output, 0)
            and (refined or records[OUTPUT - 1] == (1, 6, 70)), "wrong pre-gamma RMS boundary")
    # The eager gamma drop computed by _states is a counterfactual in the
    # refined plan; all states up through pre-gamma have the intended drops.
    states = energy._states(records, public, (CUT,))
    before, after = states[CUT]
    initial = _drop(public, phase, CUT, "output", CUT, before.towers, after.towers)
    _check_drop_transition(initial, before, after, public)
    require((before.degree, before.physical, before.nominal) == (2, initial.physical, initial.metadata)
            and after == energy.Level(53, 1, initial.target_scale, initial.target_scale),
            "wrong delayed RMS energy drop state")
    drops = [initial]
    for ssa in range(CUT + 1, output + 1):
        record = records[ssa - 1]
        op = record[0]
        require(op in (0, 1, 2, 3, 6) or (refined and op == 4), "nonlocal op in RMS event interval")
        deps = energy._dependencies(record)
        inputs = tuple(states[i][1] for i in deps)
        target = min(inputs, key=lambda state: state.towers)
        require(all(state.degree == 1 and state.physical == state.nominal == public.scale(state.towers)
                    for state in inputs), "noncanonical RMS operands")
        for edge, index, state in zip(("left", "right"), deps, inputs):
            if state.towers > target.towers:
                event = _drop(public, phase, ssa, edge, index, state.towers, target.towers)
                _check_drop_transition(event, state, target, public)
                drops.append(event)
        before, after = states[ssa]
        if op in (1, 3):
            require(before.towers == target.towers, "wrong product input basis")
            event = _drop(public, phase, ssa, "output", ssa, before.towers, after.towers)
            _check_drop_transition(event, before, after, public)
            drops.append(event)
        else:
            require(before == after == target, "wrong RMS nonproduct metadata")
    if refined:
        gamma, eager = states[-1]
        scale = public.scale(46)
        require(states[output][1] == energy.Level(46, 1, scale, scale)
                and gamma == energy.Level(46, 2, scale**2, public.big(46))
                and eager == energy.Level(45, 1, public.scale(45), public.scale(45)),
                "wrong refined RMS gamma handoff")
        return tuple(drops), gamma, eager
    require(tuple(e.ssa for e in drops if e.edge == "output") == PRODUCTS
            and tuple((e.ssa, e.edge, e.source_ssa, e.source, e.target)
                      for e in drops if e.edge != "output") == ALIGNMENTS,
            "RMS drop inventory differs")
    return tuple(drops)


@dataclass(frozen=True)
class RefinedPhase:
    shape: tuple[int, int]
    events: tuple[Drop, ...]
    gamma: energy.Level  # Undropped owner passed to projection.
    eager_gamma: energy.Level  # Counterfactual packed-wire state.


def _refined_preflight(candidate, gamma, *, rms_rescale=1, check_work=None, descriptor_k4=False):
    variant = _refined_variant(rms_rescale)
    if check_work is not None:
        variant["check_work"] = check_work
    if descriptor_k4:
        variant["descriptor_k4"] = True
    schedules = comparison._check_refined_packed_schedule(candidate, gamma, **variant)
    public = energy.parameters.public_profile()
    phases = []
    for phase, (_, plan, *_), schedule in zip(U.TWO_DECODE_SHAPES, candidate.phases, schedules, strict=True):
        count, = unpack_from("<H", plan)
        records = tuple((op, left, right) for op, left, right, _, _ in packed_records(plan, 0, count, U.SLOTS))
        events, handoff, eager = _event_schedule(phase, records, public, refined=True, rms_rescale=rms_rescale)
        require(len(events) == len(schedule.drops) == 55, "wrong refined RMS event count")
        for event, cut in zip(events, schedule.drops, strict=True):
            require(
                (event.stage, event.phase, event.ssa, event.edge, event.source_ssa, records[event.ssa - 1][1:],
                 event.source, event.divisor_towers, event.target, event.scalar or 0, event.drift)
                == (STAGE, phase, cut.ssa, cut.edge, cut.owner_ssa, cut.operands, cut.source_towers,
                    cut.drop_input_towers, cut.target_towers, cut.scalar_word, cut.nominal_drift),
                "refined RMS ordered events differ from packed cuts",
            )
        require((count, handoff.towers, handoff.degree, eager.towers)
                == (schedule.gamma_ssa, schedule.gamma_towers, schedule.gamma_degree, schedule.eager_gamma_towers),
                "refined RMS gamma handoff differs from packed cuts")
        phases.append(RefinedPhase(phase, events, handoff, eager))
    return tuple(phases)


def refined_preflight(*, rms_rescale=1):
    """Audit generated refined RMS event geometry only; no sensitivity or error bound."""
    variant = _refined_variant(rms_rescale)
    return _refined_preflight(*_generated_refined(**variant), **variant)


def _generated_refined(*, rms_rescale=1):
    variant = _refined_variant(rms_rescale)
    staged, binding, skip = U._generated_composition_operands()
    candidate = U._candidate(staged, binding, skip, tail_profile=U.TailProfile.CONTINUATION_PRE64,
                              refined=True, refined_rms=True, **variant)
    return candidate, staged[1]


def _refined_variant(rms_rescale):
    # Preserve the legacy generated-only entry point and require an explicit K4.
    _refined_cut(rms_rescale)
    return {} if rms_rescale == 1 else {"rms_rescale": rms_rescale}


@dataclass(frozen=True)
class Graph:
    phase: tuple[int, int]
    records: tuple
    coefficients: dict
    leaves: dict
    fanout: dict
    events: tuple[Drop, ...]
    rms_rescale: int = 1

    @property
    def output(self):
        return len(self.records) - 1  # The final record is gamma, outside the replay.

    @property
    def direct_ssa(self):
        return _refined_cut(self.rms_rescale)[0]

    def leaf_box(self, ssa):
        leaf = self.leaves[ssa]
        return leaf if isinstance(leaf, tuple) else U._point(leaf)


def _fanout(records, output, direct):
    uses = {ssa: [] for ssa in (direct, *range(CUT, output + 1))}
    for ssa in range(CUT + 1, output + 1):
        for edge, source in zip(("left", "right"), energy._dependencies(records[ssa - 1])):
            require(source in uses and source < ssa, "RMS window dependency escaped cut")
            uses[source].append((ssa, edge))
    require(all(uses[ssa] for ssa in uses if ssa != output), "dead branch in RMS window")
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


def _graph(phase, wire, source, cut, public, *, events=None, rms_rescale=1):
    records = tuple(unpack_from("<HHH", raw) for raw in wire)
    output = len(records) - 1
    direct, _ = _refined_cut(rms_rescale)
    coeffs = {}
    for ssa, raw in enumerate(wire[CUT:output], CUT + 1):
        if records[ssa - 1][0] in (2, 3, 6):
            coeff = np.frombuffer(raw, "<f8", offset=6)
            require(coeff.size in (1, U.SLOTS) and np.isfinite(coeff).all(), "wrong RMS constant extent")
            coeffs[ssa] = coeff
    leaves = {direct: source * (64 // rms_rescale), CUT: cut}
    if events is None:
        events = _event_schedule(phase, records, public)
    return Graph(phase, records, coeffs, leaves, _fanout(records, output, direct), events, rms_rescale)


def _pinned_graph(pinned, public, **variant):
    phase, wire, source, cut = pinned
    return _graph(phase, wire, np.frombuffer(source, "<f8"), np.frombuffer(cut, "<i8") / 256, public, **variant)


def _graphs():
    public = energy.parameters.public_profile()
    return tuple(_pinned_graph(pinned, public) for pinned in _pinned_inputs())


def _refined_graphs(candidate, gamma, *, rms_rescale=1):
    phases = _refined_preflight(candidate, gamma, rms_rescale=rms_rescale)
    public = energy.parameters.public_profile()
    graphs = []
    # The pinned legacy replay supplies only the clear square-sum leaf.
    # Refined events and coefficients come from the refined wire.
    for audit, (source, plan, *_), (shape, legacy_wire, legacy_source, cut), pin in zip(
            phases, candidate.phases, _pinned_inputs(), _REFINED_SUFFIX_PINS, strict=True):
        wire = tuple(U._audit_packed_wire(plan, "Q54 refined RMS sensitivity"))
        source_bytes = source.tobytes()
        require(audit.shape == shape and source_bytes == legacy_source, "refined RMS energy source differs")
        require(wire[:CUT] == legacy_wire[:CUT], "refined RMS energy prefix differs")
        if rms_rescale == 1:
            digest = sha256(b"".join(wire[CUT:_REFINED_OUTPUT])).hexdigest()
            require(digest == pin, "refined RMS sensitivity suffix differs")
        # K4's independent payload pin is checked in _refined_preflight.
        graphs.append(_pinned_graph((shape, wire, source_bytes, cut), public, events=audit.events,
                                    rms_rescale=rms_rescale))
    return tuple(graphs)


def _bound_k4_graph(audit, wire, source, points, public):
    return _graph(audit.shape, wire, source, points[CUT].square_box(), public, events=audit.events, rms_rescale=4)


def _clear(graph):
    values = {ssa: graph.leaf_box(ssa) for ssa in graph.leaves}
    for ssa in range(CUT + 1, graph.output + 1):
        op, left, rhs = graph.records[ssa - 1]
        a = values[left]
        if op == 4:
            values[ssa] = -a[1], -a[0]
            continue
        b = values[rhs] if op in (0, 1) else U._point(graph.coefficients[ssa])
        values[ssa] = (U._times if op in (1, 3) else U._plus)(a, b)
    return values


def _reverse(graph, values):
    """Signed outward intervals; node adjoints accumulate every fanout edge."""
    one = U._point(np.ones(U.SLOTS))
    adjoints = {graph.output: one}
    edges = {}
    for ssa in range(graph.output, CUT, -1):
        op, left, rhs = graph.records[ssa - 1]
        for edge, source in zip(("left", "right"), energy._dependencies(graph.records[ssa - 1])):
            local = one
            if op == 1:
                local = values[rhs if edge == "left" else left]
            elif op == 3:
                local = U._point(graph.coefficients[ssa])
            elif op == 4:
                local = -one[1], -one[0]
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
    graph = _pinned_graph(pinned, energy.parameters.public_profile())
    if events is not None:
        require(type(events) is tuple and len(events) == len(graph.events)
                and all(_same_event(event, expected) for event, expected in zip(events, graph.events, strict=True)),
                "RMS ordered event ledger differs")
    result = _sensitivities(graph)
    require(max(result.row_bound[:graph.phase[0]]) <= LIMIT, "RMS active derivative pilot exceeds 18.75")
    return result


def refined_replay(*, rms_rescale=1):
    """Return generated refined same-root sensitivities and UNIT-weighted diagnostics.

    No limit is enforced here: the legacy pilot limit is only a comparison
    reference. These diagnostics exclude physical drift and finite errors.
    """
    variant = _refined_variant(rms_rescale)
    return tuple(map(_sensitivities, _refined_graphs(*_generated_refined(**variant), **variant)))


def _sensitivities(graph):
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
