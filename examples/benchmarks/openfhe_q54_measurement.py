"""Generated Q54 attention allocation experiment; CPU fixtures only.

Native hook map for ba85b759 and serial native64 OpenFHE b59e1f29:

* provider_probe.cpp: bracket each evaluate_packed_plan call from
  evaluate_packed_block, after HeadPair::run_head verifies its inputs. Census
  the actual K/V control blocks (borrowed SSA 1/2, never charged twice), the
  other Q43 query or completed Q20 projection, and the SSA result owners.
  Record the actual buffer births, raw SSA 133, post-drop/pre-scale-reset
  SSA 133, and the state after last-use resets. A reset is not a physical
  free when another strong owner or moved buffer survives.
* EvalMult: instrument LeveledSHERNS::EvalMult (both alignment clones and
  AdjustForMultInPlace), LeveledSHEBase::EvalMultCore (convolution and its
  three output polynomials), and keyed EvalMult/KeySwitchCore (the third
  component and switch outputs may coexist). Cover SSA 3 and 126, plus
  all other evaluator operations, including plaintext encoding.
* EvalRotate -> EvalAtIndex -> EvalAutomorphism -> EvalAutomorphismCore:
  instrument every physical switch, including SSA 15/22 and each +4 at
  127/129/130/132. Join native `values.size()` to canonical SSA (including
  owner IDs) through `Boundary.site.executed_ssa` for reordered SSA 34–47.
  In keyswitch-hybrid.cpp instrument
  EvalKeySwitchPrecomputeCore (partition, complement and digit copies), EvalFastKeySwitchCoreExt
  (extended accumulators), and the ApproxModDown and AutomorphismTransform
  calls in the core. Include the automorphism map and preserve the preceding
  rotation result through successor allocation if they overlap.
* ModReduceInternalInPlace -> DropLastElementAndScale: count the moved-out
  last limb until its storage actually dies, and the serial scratch limb.
  Check raw and dropped SSA 133 at the seams in openfhe_q54_measurement_parity.

Semantic hooks tag the allocations; they cannot see in-expression peaks
alone. A native producer needs a lossless allocator census (including backing
capacity, implicit STL/NativeVector copies, realloc overlap, NTT and other
ancillary allocations) and independent per-scope counts for completeness.
Tag NativeVectorT::m_data backing at the allocator, not NativeVectorT shell
creation/destruction; verify both ciphertext components' ordered limb
backings at each census. Instrument PolyImpl::SwitchFormat/NTT work and
scalar/vector heap allocations as well. Preallocate a bounded event arena
(proposed 1 MiB including allocation-ID bookkeeping, drain/reuse per site).
An overflow or unclassified allocation must invalidate the run.
Emit monotonic sequence/time, storage IDs with no address leakage, and no
coefficient data in allocation events. Preexisting context/keys/caches still
need separate baseline and aggregate RSS accounting. The uses copy and value
capacity (provider_probe.cpp:1304–1305) count until return. New cache
residency needs a separate lifetime and budget. Never infer physical budget
from logical SSA counts or sampled RSS alone.

Hard blocker: HeadPair secures live ownership at ba85b759, but its caller
still passes the ordinary plan to evaluate_packed_plan. The delayed fixture
has no reachable caller. This module supplies no native producer, confirms
no inter-head projection/KV seal overlap, and cannot authorize native or
live publication (which still requires 15-stage key retirement and finish).

--delayed-score compares allocation models on the same packed bytes. It
retains the keyed Q43 score through the rotation/add prefix, then reduces
two distinct owners in place. It does not measure noise or native fit.

--joint-attention models the delayed RMS/repack handoff from a6501399
followed by delayed score, Q28 reciprocal, and delayed value attention.
That native revision stops at the handoff. Its session RMS audit backing
is distinct from the proposed trace reservations and survives both heads.
"""

import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
from struct import unpack_from

from examples.benchmarks import openfhe_fixed_upstream as upstream
from examples.benchmarks.openfhe_q54_execution_error_parameters import TOP, public_profile
from examples.benchmarks.openfhe_q54_measurement_parity import (
    OBSERVER_BYTES,
    RING,
    State,
    check_public_drop,
    generated_chunks,
)

MIB = 1 << 20
LIMB_BYTES = RING * 8
EVENT_ARENA_BYTES = MIB
EVALUATOR_MINIMUM = {"uses_vector": 139 * 4, "values_vector": 139 * 16}
RESERVATIONS = {"observer": OBSERVER_BYTES, "event_arena": EVENT_ARENA_BYTES}
# Same two ring-sized int64 arrays and 16 KiB allowance used by
# measurement_rms.RMS_AUDIT_BYTES and the repack replay. The separate repack
# odd-root arena is freed before Attention key replacement.
RMS_AUDIT_BYTES = OBSERVER_BYTES
TOWER_CAP = upstream._ATTENTION_LIVE_TOWERS
SCRATCH_CAP = 416 * MIB
SIBLING = -1
ENTRY = (upstream.SCORE_TOWERS, upstream.SCORE_TOWERS, upstream.VALUE_TOWERS)
Q_PER_PARTITION = 27
DIGIT_ASSEMBLY = (
    ("allocate", "digit_copy"),
    ("allocate", "digit_complement"),
    ("allocate", "digits"),
    ("retire", "digit_complement"),
    ("retire", "digit_copy"),
)


@dataclass(frozen=True)
class Site:
    ssa: int
    action: str
    substep: int = 0

    @property
    def executed_ssa(self):
        if self.ssa in (46, 47):
            return self.ssa - 12
        return self.ssa + 2 if 34 <= self.ssa <= 45 else self.ssa


@dataclass(frozen=True)
class Boundary:
    site: Site
    owners: tuple[tuple[int, int], ...]  # ciphertext identity -> logical towers
    footprint: tuple[tuple[str, int], ...] = ()
    rotation_carry: int = 0
    drops_result: bool = False
    score_state: State | None = None
    divided_scale: float | None = None


def _boundary(site, owners, footprint=(), *, rotation_carry=0, drops_result=False,
              score_state=None, divided_scale=None):
    return Boundary(site, tuple(sorted(owners.items())), tuple(footprint), rotation_carry, drops_result,
                    score_state, divided_scale)


def _switch_footprint(q, *, rotate):
    """Live minima at the first P→Q basis-switch return, excluding carry.

    P20 and two partitions of up to 27 Q limbs are pinned
    (rns-cryptoparameters.cpp:89–98 computes ceil(54/2)). b59e1f29
    EvalKeySwitchPrecomputeCore:304–318/355–365 returns ceil(q/27) QP
    digits; EvalFastKeySwitchCoreExt:403–406 retains two QP accumulators.
    EvalAutomorphismCore:406,418,426–431 keeps the map and both accumulators
    live while the QP transform temporary calls ApproxModDown:1027–1040.
    Its RHS constructs Q output (ApproxSwitchCRTBasis:943) before move
    assignment destroys P backing. The caller's assignment to `result`
    (provider:1344–45) has yet to run, so its prior Q pair is still live.
    Multiply has three Q convolution components instead of the map and QP
    transform (base-leveledshe.cpp:205–213, keyswitch-hybrid.cpp:295–297,
    375–386). cv[0:2] remain mutable through relinearization, so neither
    component transfers early even if its backing ID stays unchanged.
    At first-down fill, the product floor is 3Q + 4(Q+P) + 2Q
    for these two-digit sites: 467 MiB at Q43 and 422 MiB at Q38,
    before the expression limb, observer and other reservations.
    Earlier, Q43 product digit assembly retains 63 MiB prior digit, 16 MiB
    source partition, 47 MiB complement, 63 MiB destination and 129 MiB
    convolution before fixed charges.
    Q42 repeated rotations retain 458.515625 MiB at this earlier seam.
    In the next window the Q answer replaces P storage in the accounting:
    481.515625 MiB at Q42 (427.515625 MiB at Q36), including the parity
    observer and excluding event storage, evaluator vectors and overhead.
    These are source-derived retained buffers, not measured capacities/RSS.
    """
    extended = (q + upstream.P) * LIMB_BYTES
    result = [
        ("digits", ((q + Q_PER_PARTITION - 1) // Q_PER_PARTITION) * extended), ("extended", 2 * extended),
        ("part_p", upstream.P * LIMB_BYTES), ("basis_switch", q * LIMB_BYTES),
    ]
    if rotate:
        result.extend((("transform", extended), ("permutation", RING * 4)))
    else:
        result.extend((("product", q * LIMB_BYTES), ("product_pair", 2 * q * LIMB_BYTES)))
    return result


def _first_down_footprint(footprint):
    # dcrtpoly-impl.h:1040–1054 and poly-impl.h:263–267,288–292.
    # After P→Q assignment, the full switched Q remains live while filling
    # ans. Last iteration: q-1 committed, plus distinct Minus/Times buffers.
    down = {k: size for k, size in footprint.items() if k not in ("part_p", "alignment")}
    down["mod_down"] = down["basis_switch"]
    down["down_expression"] = LIMB_BYTES
    return down


W_FORK = 139  # separate cloned weight; no packed-wire SSA
SCORE_DROPS_AFTER = {18: 16, 23: 23}
SCORE_GRAPH = (
    (1, 0, 1), (5, 3, 32), (0, 3, 4), (5, 5, 64), (0, 5, 6),
    (5, 7, 64), (5, 8, 64), (0, 7, 9), (5, 10, 256), (0, 10, 11),
    (5, 12, 512), (0, 12, 13), (5, 14, 1024), (0, 14, 15), (5, 16, 4),
    (0, 16, 17), (5, 18, 4), (5, 19, 4), (0, 18, 20), (5, 21, 16),
    (0, 21, 22), (3, 23, 0), (0, 16, 24),
)
SCORE_ROTATIONS = (
    (4, (32,)), (6, (64,)), (8, (64,)), (9, (64,)), (11, (256,)),
    (13, (512,)), (15, (512, 512)), (17, (4,)), (19, (4,)), (20, (4,)),
    (22, (4, 4, 4, 4)),
)


def _attention_program(phase):
    if type(phase) is not int or not 0 <= phase < len(upstream.TWO_DECODE_SHAPES):
        raise ValueError("unsupported phase")
    plan = upstream.PackedSchedule(upstream.SLOTS, ENTRY[0], value_towers=ENTRY[2])
    terminal = upstream.mean_centered_attention_context(
        plan, 0, 1, 2, ordinal=phase, shapes=upstream.TWO_DECODE_SHAPES,
    )
    return plan.encode(terminal, output_towers=upstream.CONTEXT_TOWERS, early_reductions=True)


def _score_schedule(nodes, order):
    """Audit the unchanged prefix and its conditional rescale schedule."""
    prefix = order[:len(SCORE_GRAPH)]
    if prefix != tuple(range(3, 26)) or tuple(nodes.get(ssa) for ssa in prefix) != SCORE_GRAPH:
        raise ValueError("delayed score graph or order differs")
    rotations = tuple((ssa, upstream.ROTATION_CHAINS.get(rhs, (rhs,)))
                      for ssa in prefix for op, _, rhs in (nodes[ssa],) if op == 5)
    if rotations != SCORE_ROTATIONS:
        raise ValueError("delayed score physical rotations differ")
    profile = public_profile()
    basis = tuple(modulus for modulus, _ in profile.q[:43])
    scale43 = float(profile.scale(43))
    state = (basis, 2, scale43 * scale43)
    scale42 = float(profile.scale(42))
    divided = state[2] / basis[-1]
    # Same binary64 division as ModReduceInternalInPlace, before the
    # consumer-facing nominal scale reset. Keep both values in the evidence.
    if ENTRY[:2] != (43, 43) or divided != scale42:
        raise ValueError("delayed score Q43 to Q42 rescale differs")

    raw = {}
    live = {}
    for ssa in range(3, 24):
        op, left, rhs = nodes[ssa]
        result = state if op == 1 else live[left]
        if result != state or op == 0 and result != live[rhs]:
            raise ValueError("delayed score operands require equal Q43 states")
        q, degree, scale = result
        raw[ssa] = State(ssa, TOP - len(q), degree, scale, q, format="evaluation")
        live[ssa] = result
        if ssa in SCORE_DROPS_AFTER:
            live[SCORE_DROPS_AFTER[ssa]] = (basis[:-1], 1, scale42)

    resumed = (basis[:-1], 1, scale42)
    if live.get(16) != resumed or live.get(23) != resumed:
        raise ValueError("delayed score consumers require nominal Q42 inputs")
    drops = {ssa: State(ssa, TOP - 42, 1, scale42, basis[:-1], format="evaluation")
             for ssa in SCORE_DROPS_AFTER.values()}
    return raw, drops, divided


def attention_boundaries(phase, head, *, q28=False, delayed_score=False, joint=False):
    """Rebuild census from one pinned attention program, without a full plan."""
    if joint and not (delayed_score and q28):
        raise ValueError("joint attention boundaries require delayed score and Q28")
    program = _attention_program(phase)
    if type(head) is not int or head not in (0, 1):
        raise ValueError("unsupported head")
    order = upstream._DELAYED_VALUE_ORDER
    upstream._check_delayed_value_order(program, order)
    if joint and (sha256(program).hexdigest() != upstream._DELAYED_VALUE_PROGRAMS[phase]
                  or ENTRY != (43, 43, 24) or upstream.RESIDUAL_TOWERS != 20):
        raise ValueError("joint attention phase program or repack owner basis differs")
    schedule = {step.ssa: step for step in upstream._delayed_value_schedule(program)}
    records = upstream._audit_packed_wire(program, "Q54 measurement")
    nodes = {ssa: unpack_from("<HHH", record) for ssa, record in enumerate(records, 3)}
    deps = {ssa: (left, rhs) if op in (0, 1) else (left,) for ssa, (op, left, rhs) in nodes.items()}
    score, score_drops, divided = _score_schedule(nodes, order) if delayed_score else ({}, {}, None)
    if q28:
        if deps[126] != (103, 2) or nodes[103][0] != 1 or nodes[110][0] != 0:
            raise ValueError("Q28 fork no longer matches the audited wire")
        deps[126] = (W_FORK, 2)
        deps[W_FORK] = (103,)
    remaining = Counter(dep for edges in deps.values() for dep in edges)
    owners = dict(enumerate(ENTRY))
    owners[SIBLING] = ENTRY[0] if head == 0 else upstream.RESIDUAL_TOWERS
    yield _boundary(Site(0, "enter"), owners)
    for ssa in order:
        op, left, rhs = nodes[ssa]
        raw_towers = min(owners[dep] for dep in deps[ssa])
        score_state = score.get(ssa)
        if score_state is not None and any(owners[dep] != len(score_state.basis) for dep in deps[ssa]):
            raise ValueError("delayed score operand backing disagrees with Q43 state")
        if delayed_score and ssa in (24, 25):
            expected_inputs = (42,) if ssa == 24 else (42, 41)
            if tuple(owners[dep] for dep in deps[ssa]) != expected_inputs:
                raise ValueError("delayed score consumer backing differs from eager schedule")
        if q28 and 103 <= ssa <= 110 and raw_towers != 28:
            raise ValueError("Q28 reciprocal window basis mismatch")
        if ssa in schedule and raw_towers != len(schedule[ssa].before_reduce.q):
            raise ValueError("delayed raw basis disagrees with attention schedule")
        drop = (op in (1, 3) and ssa != 126) or ssa == 133
        if score_state is not None:
            drop = False
        drop = (drop and not (q28 and ssa == 103)) or (q28 and ssa == 110)
        if op == 5:
            chain = upstream.ROTATION_CHAINS.get(rhs, (rhs,))
            for index, _ in enumerate(chain):
                last = index == len(chain) - 1
                if last:
                    owners[ssa] = raw_towers
                yield _boundary(
                    Site(ssa, "rotate", index), owners, _switch_footprint(raw_towers, rotate=True),
                    rotation_carry=0 if last else raw_towers * 2 * LIMB_BYTES, score_state=score_state,
                )
        else:
            owners[ssa] = raw_towers
            scratch = ()
            if op == 1:
                scratch = _switch_footprint(raw_towers, rotate=False)
                inputs = [owners[dep] for dep in deps[ssa]]
                if len(set(inputs)) > 1:
                    scratch.append(("alignment", 2 * sum(inputs) * LIMB_BYTES))
            elif op == 0 and owners[left] != owners[rhs]:
                # EvalAdd clones left into the result, then clones right.
                scratch = [("alignment", 2 * owners[rhs] * LIMB_BYTES)]
                if owners[left] > raw_towers:
                    scratch.append(("add_left_tail", 2 * (owners[left] - raw_towers) * LIMB_BYTES))
            elif op in (3, 6):
                scratch = (("encoding", raw_towers * LIMB_BYTES),)
            yield _boundary(Site(ssa, "raw" if ssa == 133 else "arithmetic"), owners, scratch,
                            drops_result=drop or ssa in score_drops, score_state=score_state)
        if drop:
            owners[ssa] -= 1
            yield _boundary(Site(ssa, "drop"), owners, (("drop", LIMB_BYTES),))
        for dep in deps[ssa]:
            remaining[dep] -= 1
            if not remaining[dep] and dep not in (1, 2):
                del owners[dep]
        yield _boundary(Site(ssa, "after_last_use"), owners)
        if delayed_score and ssa in SCORE_DROPS_AFTER:
            target = SCORE_DROPS_AFTER[ssa]
            consumer = 25 if target == 16 else 24
            if remaining[target] != 1 or target not in deps[consumer] or owners.get(target) != 43:
                raise ValueError("delayed score drop requires one surviving Q43 owner and one consumer")
            owners[target] -= 1
            yield _boundary(Site(target, "drop"), owners, (("drop", LIMB_BYTES),),
                            score_state=score_drops[target], divided_scale=divided)
        if q28 and ssa == 110:
            owners[W_FORK] = owners[103]
            yield _boundary(Site(W_FORK, "fork"), owners)
            owners[W_FORK] -= 1
            yield _boundary(Site(W_FORK, "drop"), owners, (("drop", LIMB_BYTES),))
            remaining[103] -= 1
            if remaining[103]:
                raise ValueError("unexpected remaining use of Q28 reciprocal weight")
            del owners[103]
            yield _boundary(Site(W_FORK, "after_last_use"), owners)
    # Outgoing census: these owners transfer to the caller; no free implied.
    yield _boundary(Site(138, "handoff"), owners)
    yield _boundary(Site(138, "return"), owners)


@dataclass(frozen=True)
class Event:
    sequence: int
    tick: int
    site: Site
    action: str
    allocation: int = 0
    bytes: int = 0
    kind: str = ""
    owner: int | None = None
    counts: tuple[int, int] | None = None
    pair: tuple[tuple[int, ...], tuple[int, ...]] | None = None
    position: tuple[int, int] | None = None


@dataclass(frozen=True)
class Peaks:
    logical_towers: int
    physical_towers: int
    scratch_bytes: int
    observer_bytes: int
    simultaneous_bytes: int  # coefficient payload + scratch, without baseline
    scratch_site: Site
    rotation_switches: tuple[tuple[Site, int], ...]
    first_down_sites: tuple[tuple[Site, int], ...]
    second_down_sites: tuple[tuple[Site, int], ...]
    violations: tuple[tuple[Site, int, int], ...]  # site, physical payload bytes, scratch bytes
    site_peaks: tuple[tuple[Site, int, int, int], ...]  # site, logical towers, physical bytes, scratch bytes
    ext_returns: tuple[tuple[Site, int], ...]


class CapExceeded(ValueError):
    def __init__(self, report):
        self.report = report
        site, payload, scratch = report.violations[0]
        super().__init__(f"{site}: physical tower or scratch overlap exceeds cap "
                         f"(payload={payload}, scratch={scratch} bytes)")


SCRATCH_KINDS = frozenset({
    "alignment", "alignment_tail", "add_left_tail", "product", "digits", "extended", "mod_down", "permutation",
    "rotation_result", "encoding", "drop", "part_p", "basis_switch", "transform",
    "digit_copy", "digit_complement", "down_expression", "product_pair", "operation_pair", "other",
})


def _pair_ids(event, live, positions, towers, kind):
    pair = event.pair
    if (event.allocation or event.bytes or event.kind or event.owner is not None or event.counts is not None
            or event.position is not None
            or type(pair) is not tuple or len(pair) != 2
            or any(type(component) is not tuple or len(component) != towers for component in pair)):
        raise ValueError("malformed complete ciphertext return census")
    ids = (*pair[0], *pair[1])
    if (any(type(i) is not int or live.get(i) != (LIMB_BYTES, kind, None)
            or positions.get(i) != divmod(offset, towers) for offset, i in enumerate(ids))
            or len(set(ids)) != 2 * towers):
        raise ValueError("ciphertext return needs unique immutable component backing IDs")
    return ids


def _product_backing(live, positions, towers):
    pair = {positions.get(i): i for i, (size, kind, owner) in live.items()
            if (size, kind, owner) == (LIMB_BYTES, "product_pair", None)}
    third = tuple(i for i, v in live.items() if v == (towers * LIMB_BYTES, "product", None))
    if (pair.keys() != {(c, j) for c in range(2) for j in range(towers)} or len(third) != 1
            or sum(kind == "product_pair" for _, kind, _ in live.values()) != 2 * towers):
        raise ValueError("complete ordered convolution backing required before first digits")
    return tuple(tuple(pair[c, j] for j in range(towers)) for c in range(2)), third[0]


def _ordered_operation_pair(live, positions, towers):
    ids = tuple(i for i, value in live.items() if value == (LIMB_BYTES, "operation_pair", None))
    if len(ids) != 2 * towers or any(positions.get(i) != divmod(j, towers) for j, i in enumerate(ids)):
        raise ValueError("right alignment clone requires complete ordered left result pair")
    return ids[:towers], ids[towers:]


def _head_reservations(joint, *, split, q28, strict_drop, delayed_score, return_census):
    if not joint:
        return RESERVATIONS
    if not (split and q28 and strict_drop and delayed_score) or return_census:
        raise ValueError("joint attention requires delayed score, Q28, split HYBRID and strict drops")
    return RESERVATIONS | {"rms_audit": RMS_AUDIT_BYTES}


def reconstruct(phase, head, events, *, return_census=False, split=False, q28=False, strict_drop=False,
                delayed_score=False, joint=False):
    """Replay one head's contiguous, lossless trace; peak after every event.

    Payload allocations represent native64 backing limbs (groups permitted
    only if their lifetimes match). Retained physical storage after a move
    keeps its allocation ID. Checkpoints carry allocation/free counts from
    the producer's independent census, not counts inferred by this consumer.
    The required simultaneous minima reject tagged placeholders, but are
    not a substitute for the lossless native allocator and ordered limb
    census. Caps are reported after full replay so later sites are audited.

    The optional research candidate requires caller-side EvalRotate return
    hooks after all callee temporaries die, before assignment destroys the
    preceding return (provider:1344–45). Ordered backing IDs come from both
    actual components, not a running count. Both modes charge the entire
    mutable convolution to scratch until the checked keyed return. Model
    witnesses simulate those hooks; there is no native allocation evidence.
    Split witnesses exercise the distinct public extension → consume digits
    → mod-down path. Q28 models a local W clone, outside packed SSA storage.
    Strict drop witnesses model only the serial warm-table backing sequence;
    attributing same-sized native allocations still needs independent evidence.
    """
    if split and return_census or q28 and not split:
        raise ValueError("Q28 requires strict split HYBRID; physical return census is separate")
    if delayed_score and not strict_drop:
        raise ValueError("delayed score requires strict last-limb replay")
    reservations = _head_reservations(joint, split=split, q28=q28, strict_drop=strict_drop,
                                      delayed_score=delayed_score, return_census=return_census)
    events = iter(events)
    end = object()
    live = {}
    positions = {}
    owners = Counter()
    # Checked results keep their returned component order even after their
    # backing is reclassified as resident payload.
    owner_pairs = {}
    scratch_kinds = Counter()
    previous_owners = {}
    sequence = tick = allocation = scratch = payload = 0
    logical_peak = tower_peak = scratch_peak = observer_peak = combined_peak = 0
    scratch_site = Site(0, "enter")
    rotation_switches = []
    first_down_sites = []
    second_down_sites = []
    violations = {}
    site_peaks = []
    ext_returns = []
    carry_kind = "physical_rotation" if return_census else "rotation_result"
    physical_carry = 0
    for boundary in attention_boundaries(phase, head, q28=q28, delayed_score=delayed_score, joint=joint):
        expected = {owner: towers * 2 * LIMB_BYTES for owner, towers in boundary.owners}
        births = expected.keys() - previous_owners.keys()
        carry_in = {identity: size for identity, (size, kind, _) in live.items() if kind == carry_kind}
        carry_bytes = sum(carry_in.values())
        new_results = set()
        counts = [0, 0]
        minima = dict(boundary.footprint)
        alignment = minima.pop("alignment", 0)
        add_left_tail = minima.pop("add_left_tail", 0)
        digit_bytes = minima.get("digits", 0)
        q = minima.get("basis_switch", 0) // LIMB_BYTES
        qp = (q + upstream.P) * LIMB_BYTES
        digit_steps = (digit_bytes // qp) * len(DIGIT_ASSEMBLY)
        split_site = split and bool(digit_bytes)
        if split_site:
            del minima["digits"]
        down = _first_down_footprint(minima) if "basis_switch" in minima else {}
        if digit_bytes:
            second_minima = minima | {"extended": minima["extended"] // 2}
            second_down = down | {"extended": second_minima["extended"], "mod_down": 2 * down["mod_down"]}
        saw_alignment = not alignment
        saw_footprint = not minima
        saw_down = not down
        first_sequence = sequence
        logical_towers = sum(towers for _, towers in boundary.owners)
        logical_peak = max(logical_peak, logical_towers)
        site_payload, site_scratch = payload, scratch
        rotation = boundary.site.action == "rotate"
        product = "product" in minima
        aligned_product = product and bool(alignment)
        aligned_add = not product and bool(alignment)
        encoding = minima.get("encoding", 0)
        dropping = "drop" in minima
        drop_pair = owner_pairs.get(boundary.site.ssa) if dropping else None
        if dropping and drop_pair is None:
            raise ValueError("drop requires a checked ordered ciphertext return")
        # ModReduceInternalInPlace visits both polys in order; each
        # DropLastElementAndScale moves that poly's final limb before scaling.
        drop_tails = tuple(part[-1] for part in drop_pair) if dropping else ()
        next_tail = 0
        serial_drop = dropping and strict_drop
        pairs_per_component = len(drop_pair[0]) - 1 if serial_drop else 0
        component_events = 2 * pairs_per_component + 1
        adjusted_bytes = 4 * minima["product"] if aligned_product else 0
        clone_tail_bytes = alignment - adjusted_bytes if aligned_product else 0
        adjusted = None
        left_pair = left_tail = right_clone = None
        switch_buffers = {"part_p", "basis_switch"}
        if rotation:
            switch_buffers.add("transform")
        checked_return = product or aligned_add or boundary.drops_result or (
            (return_census or split) and boundary.site.action in ("rotate", "arithmetic", "raw", "fork")
        )
        return_action = "rotation_return" if rotation else "product_return" if product else "operation_return"
        result_kind = "mod_down" if rotation else "product_pair" if product else "operation_pair"
        returned = None
        convolution = None
        ext_pair = None
        extended_ids = []
        c0_added = False
        digit_step = 0
        down_pair = []
        down_buffers = set()
        relinearized = False
        for event in events:
            if (type(event) is not Event or type(event.sequence) is not int or event.sequence != sequence + 1
                    or type(event.tick) is not int or event.tick < tick or event.site != boundary.site):
                raise ValueError("missing, malformed or out-of-order allocation event")
            sequence, tick = event.sequence, event.tick
            # Proposed fixed native arena: at most 8192 64-byte records per
            # site; the other half is for the bounded allocator-ID census.
            if sequence - first_sequence > EVENT_ARENA_BYTES // 128:
                raise ValueError("event arena overflow")
            if serial_drop:
                # Each retained limb uses one adjacent temporary generation
                # pair; only then does the current component's moved tail die.
                component, step = divmod(sequence - first_sequence - 1, component_events)
                if component == len(drop_tails):
                    valid = step == 0 and event.action == "checkpoint"
                elif step == component_events - 1:
                    valid = event.action == "retire" and event.allocation == drop_tails[component]
                elif step % 2:
                    valid = event.action == "retire" and event.allocation == allocation
                else:
                    valid = (event.action == "allocate" and event.kind == "drop"
                             and event.bytes == LIMB_BYTES and event.owner is None)
                if not valid:
                    raise ValueError("invalid strict serial drop event")
            if event.action == "checkpoint":
                if ((event.allocation, event.bytes, event.kind, event.owner) != (0, 0, "", None)
                        or event.pair is not None or event.position is not None):
                    raise ValueError("malformed allocation checkpoint")
                if (type(event.counts) is not tuple or any(type(n) is not int for n in event.counts)
                         or event.counts != tuple(counts) or not (saw_footprint and saw_alignment and saw_down)
                         or digit_bytes and len(down_pair) != 2):
                    raise ValueError("incomplete allocator or in-call coverage")
                if expected != owners:
                    raise ValueError("wrong physical SSA or resident owner census")
                if dropping:
                    if next_tail != len(drop_tails):
                        raise ValueError("drop must retire both returned last-limb identities")
                    owner_pairs[boundary.site.ssa] = tuple(part[:-1] for part in drop_pair)
                for released in previous_owners.keys() - expected.keys():
                    owner_pairs.pop(released, None)
                if joint and scratch_kinds["rms_audit"] != RMS_AUDIT_BYTES:
                    raise ValueError("missing retained session RMS audit backing")
                if any(scratch_kinds[k] != size for k, size in reservations.items()):
                    raise ValueError("wrong observer or event arena reservation")
                persistent = 0
                for kind, minimum in EVALUATOR_MINIMUM.items():
                    actual = scratch_kinds[kind]
                    if (boundary.site.action == "return" and actual != 0
                            or boundary.site.action != "return" and actual < minimum):
                        raise ValueError("wrong evaluator vector backing")
                    persistent += actual
                carry = physical_carry if return_census else scratch_kinds["rotation_result"]
                if (carry != boundary.rotation_carry or carry_in.keys() & live.keys()
                        or scratch != sum(reservations.values()) + persistent + scratch_kinds["rotation_result"]
                         or checked_return and returned is None):
                    raise ValueError("temporary backing storage survived its scope")
                site_peaks.append((boundary.site, logical_towers, site_payload, site_scratch))
                previous_owners = expected
                break
            if aligned_product and event.action == "alignment_adjusted":
                # rns-leveledshe.cpp:217–220 clones both inputs before
                # adjustment and retains both adjusted inputs through EvalMultCore.
                clones = tuple(i for i, (_, kind, _) in live.items() if kind == "alignment")
                tails = tuple(i for i, (_, kind, _) in live.items() if kind == "alignment_tail")
                if (adjusted is not None or len(clones) != 1 or len(tails) != 1 or event.pair != (clones, tails)
                        or scratch_kinds["alignment"] < adjusted_bytes
                        or scratch_kinds["alignment_tail"] < clone_tail_bytes
                        or any(scratch_kinds[k] for k in
                               ("product", "product_pair", "digit_copy", "digit_complement", "digits"))
                        or (event.allocation, event.bytes, event.kind, event.owner, event.counts, event.position)
                        != (0, 0, "", None, None, None)):
                    raise ValueError("alignment requires complete input clone census before convolution")
                adjusted = clones[0]
                saw_alignment = True
                continue
            if aligned_add and event.action == "add_adjusted":
                # rns-leveledshe.cpp:78–94: clone left as result, clone right,
                # adjust and add in place while both clones are live.
                if (saw_alignment or right_clone not in live or left_pair is None or event.pair != left_pair
                        or scratch_kinds["alignment"] < alignment
                        or add_left_tail and left_tail not in live):
                    raise ValueError("add adjustment requires both live clones and the ordered left result")
                _pair_ids(event, live, positions, expected[boundary.site.ssa] // (2 * LIMB_BYTES), result_kind)
                saw_alignment = True
                continue
            if split_site and event.action == "key_switch_ext_return":
                if (ext_pair is not None or len(extended_ids) != 2 or event.pair != tuple((i,) for i in extended_ids)
                        or scratch_kinds["extended"] != minima["extended"] or scratch_kinds["digits"] != digit_bytes
                        or not carry_in.keys() <= live.keys() or not saw_alignment
                        or product and (convolution is None or scratch_kinds["alignment"])
                        or (event.allocation, event.bytes, event.kind, event.owner, event.counts, event.position)
                        != (0, 0, "", None, None, None)):
                    raise ValueError("missing ordered B/A extension or live digit backing")
                ext_pair = tuple(extended_ids)
                ext_returns.append((boundary.site, scratch))
                continue
            if split_site and rotation and event.action == "add_c0":
                if (ext_pair is None or c0_added or scratch_kinds["digits"] or not set(ext_pair) <= live.keys()
                        or event.allocation != ext_pair[0]
                        or (event.bytes, event.kind, event.owner, event.counts, event.pair, event.position)
                        != (0, "", None, None, None, None)):
                    raise ValueError("c0 addition must follow digit destruction and target B")
                c0_added = True
                continue
            if digit_bytes and event.action == "component_down_return":
                component = len(down_pair)
                ids = tuple(i for i, (_, kind, _) in live.items() if kind == "mod_down"
                            and all(i not in previous for previous in down_pair))
                if (len(extended_ids) != 2 or component >= 2 or (split_site and ext_pair is None)
                        or event.allocation != extended_ids[component] or event.allocation not in live
                        or not saw_down or rotation and scratch_kinds["transform"] < minima["transform"]
                        or sum(live[i][0] for i in ids) != minima["basis_switch"]
                        or event.pair != (ids, ()) or scratch_kinds["basis_switch"] or scratch_kinds["down_expression"]
                        or (event.bytes, event.kind, event.owner, event.counts, event.position) != (0, "", None, None, None)):
                    raise ValueError("missing ordered component mod-down return")
                down_pair.append(ids)
                down_buffers.clear()
                saw_footprint = saw_down = len(down_pair) == 2
                continue
            if split_site and product and event.action == "relinearize":
                if (relinearized or convolution is None or len(down_pair) != 2 or event.pair != tuple(down_pair)
                        or any(i not in live for part in down_pair for i in part) or scratch_kinds["extended"]
                        or (event.allocation, event.bytes, event.kind, event.owner, event.counts, event.position)
                        != (0, 0, "", None, None, None)):
                    raise ValueError("relinearization requires both ordered mod-down returns")
                relinearized = True
                continue
            if checked_return and event.action == return_action:
                if returned is not None:
                    raise ValueError("unexpected or early ciphertext return")
                result_bytes = 2 * minima["basis_switch"] if rotation else expected[boundary.site.ssa]
                towers = result_bytes // (2 * LIMB_BYTES)
                owner = None if rotation and boundary.rotation_carry else boundary.site.ssa
                ids = _pair_ids(event, live, positions, towers, result_kind)
                if product and convolution is not None and event.pair != convolution[0]:
                    raise ValueError("convolution backing changed before keyed return")
                if aligned_add and event.pair != left_pair:
                    raise ValueError("add result backing changed after adjustment")
                remaining = scratch - sum(scratch_kinds[k] for k in (*reservations, *EVALUATOR_MINIMUM))
                if (not (saw_down and saw_footprint and saw_alignment) or remaining != result_bytes + (carry_bytes if split else 0)
                        or not carry_in.keys() <= live.keys()):
                    raise ValueError("early ciphertext return or omitted predecessor overlap")
                if digit_bytes and (len(down_pair) != 2 or (split_site and product and not relinearized)
                                    or (rotation and tuple(down_pair) != event.pair)):
                    raise ValueError("checked return must preserve ordered mod-down result backing")
                returned = frozenset(ids)
                scratch_kinds[result_kind] -= result_bytes
                scratch -= result_bytes
                kind = carry_kind if owner is None else "payload"
                for identity in ids:
                    live[identity] = (LIMB_BYTES, kind, owner)
                if kind == "rotation_result":
                    scratch += result_bytes
                    scratch_kinds[kind] += result_bytes
                elif kind == "physical_rotation":
                    payload += result_bytes
                    physical_carry += result_bytes
                else:
                    payload += result_bytes
                    owners[owner] += result_bytes
                    owner_pairs[owner] = event.pair
                size, kind, owner, delta = 0, "other", None, 0
            elif type(event.allocation) is not int or event.counts is not None or event.pair is not None:
                raise ValueError("wrong allocation event schema")
            elif event.action == "allocate":
                if (event.allocation != allocation + 1 or type(event.bytes) is not int
                        or event.bytes <= 0 or type(event.kind) is not str):
                    raise ValueError("malformed or duplicate allocation")
                allocation = event.allocation
                if event.kind == "alignment_tail" and not aligned_product:
                    raise ValueError("clone tail allocated outside product alignment")
                if aligned_product and adjusted is not None and event.kind in ("alignment", "alignment_tail"):
                    raise ValueError("alignment backing changed after clone census")
                if aligned_product and event.kind in ("product", "product_pair") and (
                    adjusted not in live or scratch_kinds["alignment_tail"]
                ):
                    raise ValueError("convolution requires both adjusted input clones")
                if aligned_add and event.kind == "alignment":
                    if right_clone is not None:
                        raise ValueError("unexpected second right alignment clone")
                    left_pair = _ordered_operation_pair(live, positions, expected[boundary.site.ssa] // (2 * LIMB_BYTES))
                    if add_left_tail and left_tail not in live:
                        raise ValueError("right alignment clone requires complete left clone including tails")
                    right_clone = allocation
                if event.kind == "add_left_tail":
                    if (not add_left_tail or left_tail is not None or right_clone is not None
                            or event.bytes < add_left_tail):
                        raise ValueError("wrong or out-of-order left alignment tail backing")
                    left_tail = allocation
                if aligned_add and event.kind == result_kind and right_clone is not None:
                    raise ValueError("left result backing allocated after right alignment clone")
                if encoding and (event.kind == result_kind or event.kind == "payload") and scratch_kinds["encoding"] < encoding:
                    raise ValueError("plaintext backing must be live before the result is constructed")
                if dropping and event.kind == "drop":
                    original_bytes = previous_owners[boundary.site.ssa]
                    if serial_drop:
                        original_bytes -= next_tail * LIMB_BYTES
                    if owners[boundary.site.ssa] != original_bytes:
                        raise ValueError("drop expression requires original ciphertext backing")
                if digit_bytes and event.kind == "digit_copy":
                    if aligned_product and (convolution is None or adjusted in live):
                        raise ValueError("convolution must return and release adjusted clones before first digits")
                    if product and convolution is None:
                        convolution = _product_backing(live, positions, q)
                if digit_bytes and event.kind == "extended":
                    if (digit_step != digit_steps or scratch_kinds["digits"] != digit_bytes
                            or len(extended_ids) == 2 or event.bytes != minima["extended"] // 2):
                        raise ValueError("ordered B/A extension requires complete precomputed digits")
                    extended_ids.append(allocation)
                if split_site:
                    if event.kind in ("digits", "extended", "digit_copy", "digit_complement") and ext_pair is not None:
                        raise ValueError("digit or extension allocated after extended return")
                    if event.kind in ("permutation", "transform", "part_p", "basis_switch", "mod_down", "down_expression"):
                        if ext_pair is None or scratch_kinds["digits"] or rotation and not c0_added:
                            raise ValueError("mod-down or permutation before split digit destruction")
                if digit_bytes and event.kind in ("transform", "part_p", "basis_switch", "down_expression"):
                    if len(extended_ids) != 2 or len(down_pair) == 2 or event.kind in down_buffers:
                        raise ValueError("mod-down buffers require one ordered B or A computation")
                    if len(down_pair) == 1 and not down_buffers and (
                        extended_ids[0] in live or scratch_kinds["transform"]
                    ):
                        raise ValueError("A started before the B mod-down temporaries retired")
                    if event.kind == "transform" and (not rotation or scratch_kinds["permutation"] < minima["permutation"]):
                        raise ValueError("transform requires a live permutation map")
                    down_buffers.add(event.kind)
                if digit_bytes and event.kind == "mod_down" and len(down_pair) == 2:
                    raise ValueError("mod-down output allocated after both component returns")
                if event.position is not None:
                    if (not checked_return or event.kind != result_kind
                            or type(event.position) is not tuple or len(event.position) != 2
                            or any(type(n) is not int for n in event.position)):
                        raise ValueError("malformed backing position")
                    positions[allocation] = event.position
                live[allocation] = (event.bytes, event.kind, event.owner)
                size, kind, owner = live[allocation]
                delta = size
                counts[0] += 1
            elif event.action == "retire":
                if ((event.bytes, event.kind, event.owner, event.position) != (0, "", None, None)
                        or event.allocation not in live):
                    raise ValueError("retiring unknown or retired storage")
                if event.allocation in carry_in:
                    # Physical IDs, counted once in the current classification.
                    # In particular rotate-result → payload must not add bytes.
                    if checked_return:
                        successor = sum(live[identity][0] for identity in returned or () if identity in live)
                    else:
                        successor = sum(size for identity, (size, kind, _) in live.items()
                                        if identity not in carry_in and
                                        (kind == "rotation_result" or kind == "payload" and identity in new_results))
                    if successor != carry_bytes:
                        raise ValueError("previous rotation result retired before successor allocation")
                _, retired_kind, retired_owner = live[event.allocation]
                if aligned_product and retired_kind == "alignment_tail" and adjusted not in live:
                    raise ValueError("clone tail retired before complete alignment census")
                if aligned_product and retired_kind == "alignment":
                    if event.allocation != adjusted:
                        raise ValueError("adjusted input clones retired before complete alignment census")
                    convolution = _product_backing(live, positions, minima["basis_switch"] // LIMB_BYTES)
                if aligned_add and retired_kind in ("alignment", "add_left_tail") and not saw_alignment:
                    raise ValueError("alignment clone backing retired before add adjustment")
                if encoding and retired_kind == "encoding":
                    result_bytes = expected[boundary.site.ssa]
                    if (scratch_kinds[result_kind] if checked_return else owners[boundary.site.ssa]) != result_bytes:
                        raise ValueError("plaintext backing retired before complete result")
                if dropping and retired_kind == "payload" and (not saw_footprint or scratch_kinds["drop"]):
                    raise ValueError("ciphertext backing retired before drop expression completed")
                if retired_kind == "payload" and retired_owner in owner_pairs:
                    if dropping and retired_owner == boundary.site.ssa:
                        if next_tail >= len(drop_tails) or event.allocation != drop_tails[next_tail]:
                            raise ValueError("drop must retire the returned last limbs in component order")
                        next_tail += 1
                    elif boundary.site.action != "after_last_use" or retired_owner in expected:
                        raise ValueError("ordered ciphertext backing retired before last use")
                if split_site and retired_kind in ("digits", "extended") and ext_pair is None:
                    raise ValueError("digit or extension retired before extended return")
                if digit_bytes:
                    if retired_kind == "extended" and event.allocation not in extended_ids[:len(down_pair)]:
                        raise ValueError("extension retired before its component mod-down return")
                    if retired_kind == "transform" and ("transform" in down_buffers or not down_pair):
                        raise ValueError("transformed receiver retired before its component mod-down return")
                    if retired_kind == "permutation" and len(down_pair) != 2:
                        raise ValueError("permutation map retired before both mod-down returns")
                    if retired_kind == "mod_down" and len(down_pair) != 2:
                        raise ValueError("mod-down result retired before both component returns")
                    if not split_site and retired_kind == "digits" and len(down_pair) != 2:
                        raise ValueError("unsplit digits retired before both component returns")
                if convolution is not None and retired_kind == "product_pair":
                    raise ValueError("convolution backing retired before keyed return")
                if convolution is not None and event.allocation == convolution[1]:
                    if (not saw_down or scratch_kinds["digits"] or scratch_kinds["extended"]
                            or scratch_kinds["mod_down"] != 2 * minima["basis_switch"]
                            or split_site and not relinearized):
                        raise ValueError("convolution third component retired before switch")
                size, kind, owner = live.pop(event.allocation)
                positions.pop(event.allocation, None)
                delta = -size
                counts[1] += 1
            elif event.action == "promote":
                # E.g. mod-down backing is moved into the new ciphertext.
                # Reclassify, preserving the physical allocation and its ID.
                size, kind, owner = live.get(event.allocation, (0, "", None))
                if (checked_return or len(down_pair) != 2 or event.allocation in carry_in
                        or kind not in ("mod_down", "rotation_result")
                        or event.bytes != 0 or event.position is not None
                        or event.kind not in ("payload", "rotation_result")
                        or event.kind == "rotation_result" and
                        (kind != "mod_down" or boundary.site.action != "rotate")):
                    raise ValueError("unsupported storage promotion")
                scratch -= size
                scratch_kinds[kind] -= size
                kind, owner, delta = event.kind, event.owner, size
                live[event.allocation] = (size, kind, owner)
            else:
                raise ValueError("unsupported allocation event")
            if kind == "payload":
                if type(owner) is not int or size % LIMB_BYTES:
                    raise ValueError("wrong ciphertext backing allocation")
                if delta > 0 and (owner not in births or checked_return):
                    raise ValueError("unrecognized ciphertext owner")
                if delta > 0:
                    new_results.add(event.allocation)
                if delta < 0 and owner in (1, 2, SIBLING):
                    raise ValueError("resident owner retired before handoff")
                owners[owner] += delta
                if not owners[owner]:
                    del owners[owner]
                payload += delta
            elif kind == "physical_rotation" and owner is None and delta < 0 and event.action == "retire":
                physical_carry += delta
                payload += delta
            elif owner is None and (kind in SCRATCH_KINDS or kind in reservations or kind in EVALUATOR_MINIMUM):
                if (return_census or split) and kind == "rotation_result" and delta > 0:
                    raise ValueError("rotation backing needs an actual complete return")
                if kind == "rms_audit":
                    # Import the session coowner into this head's census once.
                    # Returning the head does not destroy the session audit.
                    if delta != RMS_AUDIT_BYTES or boundary.site.action != "enter" or scratch_kinds[kind]:
                        raise ValueError("session RMS audit backing must be exact and retained through head return")
                if kind in RESERVATIONS:
                    if delta < 0 or boundary.site.action != "enter":
                        raise ValueError("observer and event arena must stay live across the head")
                if kind in EVALUATOR_MINIMUM and boundary.site.action != ("enter" if delta > 0 else "return"):
                    raise ValueError("evaluator vector retired or replaced inside the head")
                if kind in SCRATCH_KINDS - {"other", "permutation"} and size % LIMB_BYTES:
                    raise ValueError("scratch backing must contain whole coefficient limbs")
                digit_event = (event.action, kind)
                if digit_event in DIGIT_ASSEMBLY:
                    partition, stage = divmod(digit_step, len(DIGIT_ASSEMBLY))
                    part = min(Q_PER_PARTITION, q - partition * Q_PER_PARTITION) * LIMB_BYTES
                    sizes = (part, qp - part, qp, qp - part, part)
                    if digit_step >= digit_steps or digit_event != DIGIT_ASSEMBLY[stage] or size != sizes[stage]:
                        raise ValueError("missing or incorrect ordered digit precompute overlap")
                    digit_step += 1
                scratch_kinds[kind] += delta
                scratch += delta
            else:
                raise ValueError("unsupported allocation coverage")
            # b59e1f29 base-leveledshe.cpp:426–437 and keyswitch-hybrid.cpp:375–386:
            # replace B before starting A. During A, B's Q result is still
            # live; only A's original QP backing remains in the extended pair.
            second = digit_bytes and len(down_pair) == 1
            prior_live = not second or all(i in live for i in down_pair[0])
            if (not saw_footprint and prior_live
                    and (not digit_bytes or switch_buffers <= down_buffers)
                    and all(scratch_kinds[k] >= size for k, size in (second_minima if second else minima).items())
                    and carry_in.keys() <= live.keys()):
                saw_footprint = True
                if rotation and not second:
                    rotation_switches.append((boundary.site, scratch))
            if (not saw_down and saw_footprint and prior_live and scratch_kinds["part_p"] == 0
                    and all(scratch_kinds[k] >= size for k, size in (second_down if second else down).items())
                    and carry_in.keys() <= live.keys()):
                saw_down = True
                (second_down_sites if second else first_down_sites).append((boundary.site, scratch))
            if logical_towers > TOWER_CAP or payload > TOWER_CAP * 2 * LIMB_BYTES or scratch > SCRATCH_CAP:
                violations.setdefault(boundary.site, (payload, scratch))
            site_payload, site_scratch = max(site_payload, payload), max(site_scratch, scratch)
            tower_peak = max(tower_peak, (payload + 2 * LIMB_BYTES - 1) // (2 * LIMB_BYTES))
            observer_peak = max(observer_peak, scratch_kinds["observer"])
            combined_peak = max(combined_peak, payload + scratch)
            if scratch > scratch_peak:
                scratch_peak, scratch_site = scratch, boundary.site
        else:
            raise ValueError("missing allocation checkpoint")
    if next(events, end) is not end:
        raise ValueError("trailing allocation event")
    report = Peaks(logical_peak, tower_peak, scratch_peak, observer_peak, combined_peak, scratch_site,
                   tuple(rotation_switches), tuple(first_down_sites), tuple(second_down_sites),
                   tuple((site, *sizes) for site, sizes in violations.items()), tuple(site_peaks),
                   tuple(ext_returns))
    if violations:
        raise CapExceeded(report)
    return report


def generated_events(phase, head, *, return_census=False, split=False, q28=False, strict_drop=False,
                     delayed_score=False, joint=False):
    """Source-derived retained-buffer model; no native trace or upper bound.

    Uses 4-byte uint32_t and assumes a 16-byte shared_ptr plus exact reserve
    capacity. Allocator overhead, reserve/reallocation, serial NTT and
    per-limb expression scratch, plaintext encoder extras and unmodeled
    cache growth are excluded. Rotation refusal needs none of those bytes.
    """
    if delayed_score and not strict_drop:
        raise ValueError("delayed score requires strict last-limb replay")
    reservations = _head_reservations(joint, split=split, q28=q28, strict_drop=strict_drop,
                                      delayed_score=delayed_score, return_census=return_census)
    sequence = allocation = 0
    payload = {}
    rotation_result = ()
    evaluator_vectors = ()
    for boundary in attention_boundaries(phase, head, q28=q28, delayed_score=delayed_score, joint=joint):
        site = boundary.site
        records = []

        def allocate(size, kind, owner=None, *, position=None):
            nonlocal allocation
            allocation += 1
            records.append(("allocate", allocation, size, kind, owner, None, None, position))
            return allocation

        def retire(identity):
            records.append(("retire", identity))

        def attest(action, pair):
            records.append((action, 0, 0, "", None, None, pair))

        if site.action == "enter":
            for kind, size in reservations.items():
                allocate(size, kind)
            evaluator_vectors = tuple(allocate(size, kind) for kind, size in EVALUATOR_MINIMUM.items())
        if site.action == "return":
            for identity in evaluator_vectors:
                retire(identity)

        footprint = dict(boundary.footprint)
        serial_drop = strict_drop and "drop" in footprint
        if serial_drop:
            del footprint["drop"]
        operation_pair = None
        is_product = "product" in footprint
        aligned_add = not is_product and "alignment" in footprint
        clones = None
        plaintext = allocate(footprint.pop("encoding"), "encoding") if "encoding" in footprint else None
        if "alignment" in footprint:
            if is_product:
                clone_bytes = footprint.pop("alignment")
                # Two adjusted Q pairs, charged as one census bucket, plus
                # the excess limbs discarded during adjustment.
                adjusted_bytes = 4 * footprint["product"]
                clones = allocate(adjusted_bytes, "alignment")
                tails = allocate(clone_bytes - adjusted_bytes, "alignment_tail")
                attest("alignment_adjusted", ((clones,), (tails,)))
                retire(tails)
        for owner, towers in boundary.owners:
            if owner not in payload:
                if site.action == "rotate":
                    continue
                if is_product or aligned_add or boundary.drops_result or ((return_census or split) and site.action != "enter"):
                    kind = "product_pair" if is_product else "operation_pair"
                    operation_pair = tuple(
                        tuple(allocate(LIMB_BYTES, kind, position=(component, limb)) for limb in range(towers))
                        for component in range(2)
                    )
                    payload[owner] = (towers, tuple(c[-1] for c in operation_pair),
                                      tuple(i for c in operation_pair for i in c[:-1]))
                    continue
                # Separate tail backing so drop retires storage rather than
                # destroying/recreating the retained limbs.
                tails = tuple(allocate(LIMB_BYTES, "payload", owner) for _ in range(2))
                rest = (allocate(2 * (towers - 1) * LIMB_BYTES, "payload", owner),)
                payload[owner] = (towers, tails, rest)

        if aligned_add:
            tail = allocate(footprint.pop("add_left_tail"), "add_left_tail") if "add_left_tail" in footprint else None
            clones = allocate(footprint.pop("alignment"), "alignment")
            attest("add_adjusted", operation_pair)
            if tail is not None:
                retire(tail)
        if plaintext is not None:
            retire(plaintext)
        product = allocate(footprint["product"], "product") if is_product else None
        if clones is not None:
            # The unkeyed multiply returns before keyed EvalMult switches c2.
            retire(clones)
        if "digits" in footprint:
            q_bytes = footprint["basis_switch"]
            p_bytes = footprint["part_p"]
            qp_bytes = q_bytes + p_bytes
            digits = []
            q_limbs = q_bytes // LIMB_BYTES
            for start in range(0, q_limbs, Q_PER_PARTITION):
                # keyswitch-hybrid.cpp:318–364: GetElementAtIndex returns a
                # const reference, so std::move still selects the copying
                # SetElementAtIndex overload. Both locals outlive digit fill.
                part_bytes = min(q_limbs - start, Q_PER_PARTITION) * LIMB_BYTES
                copy = allocate(part_bytes, "digit_copy")
                complement = allocate(qp_bytes - part_bytes, "digit_complement")
                digits.append(allocate(qp_bytes, "digits"))
                retire(complement)
                retire(copy)
            rotate = site.action == "rotate"
            auto_map = allocate(footprint["permutation"], "permutation") if rotate and not split else None
            extended = [allocate(qp_bytes, "extended") for _ in range(2)]
            if split:
                attest("key_switch_ext_return", tuple((i,) for i in extended))
                for identity in digits:
                    retire(identity)
                if rotate:
                    records.append(("add_c0", extended[0]))
                    auto_map = allocate(footprint["permutation"], "permutation")
            outputs = []
            components = []
            for component, identity in enumerate(extended):
                transformed = allocate(qp_bytes, "transform") if rotate else None
                part_p = allocate(p_bytes, "part_p")
                basis = allocate(q_bytes, "basis_switch")
                retire(part_p)
                # ApproxModDown's Q output is filled while the switched
                # partP (now Q) and the transformed receiver remain live.
                checked_rotation = (return_census or split) and rotate
                if checked_rotation:
                    body = tuple(allocate(LIMB_BYTES, "mod_down", position=(component, limb))
                                 for limb in range(q_limbs - 1))
                else:
                    body = (allocate(q_bytes - LIMB_BYTES, "mod_down"),)
                expression = allocate(LIMB_BYTES, "down_expression")
                position = (component, q_limbs - 1) if checked_rotation else None
                tail = allocate(LIMB_BYTES, "mod_down", position=position)
                retire(expression)
                components.append((*body, tail))
                outputs.extend((tail, *body))
                retire(basis)
                records.append(("component_down_return", identity, 0, "", None, None, ((*body, tail), ())))
                retire(identity)
                if transformed is not None:
                    retire(transformed)
            if not split:
                for identity in digits:
                    retire(identity)
            if rotate:
                retire(auto_map)
                kind = "rotation_result" if boundary.rotation_carry else "payload"
                owner = None if boundary.rotation_carry else site.ssa
                if return_census or split:
                    attest("rotation_return", tuple(components))
                else:
                    for identity in outputs:
                        records.append(("promote", identity, 0, kind, owner))
                for identity in rotation_result:
                    retire(identity)
                rotation_result = tuple(outputs) if boundary.rotation_carry else ()
                if owner is not None:
                    payload[owner] = (q_limbs, tuple(c[-1] for c in components),
                                      tuple(i for c in components for i in c[:-1]))
            else:
                if split:
                    attest("relinearize", tuple(components))
                retire(product)
                for identity in outputs:
                    retire(identity)
        elif footprint:
            for kind, size in footprint.items():
                retire(allocate(size, kind))
        if operation_pair is not None:
            attest("product_return" if is_product else "operation_return", operation_pair)
        for owner in tuple(payload):
            expected = dict(boundary.owners).get(owner)
            towers, tails, rest = payload[owner]
            if expected is None:
                for identity in (*tails, *rest):
                    retire(identity)
                del payload[owner]
            elif expected == towers - 1:
                for identity in tails:
                    if serial_drop:
                        for _ in range(expected):
                            retire(allocate(LIMB_BYTES, "drop"))
                    retire(identity)
                payload[owner] = (expected, (), rest)
        for record in records:
            sequence += 1
            yield Event(sequence, sequence, site, *record)
        sequence += 1
        yield Event(sequence, sequence, site, "checkpoint", counts=(
            sum(record[0] == "allocate" for record in records),
            sum(record[0] == "retire" for record in records),
        ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--return-census", action="store_true", help="replay diagnostic physical return census")
    parser.add_argument("--split", action="store_true", help="replay strict split HYBRID candidate")
    parser.add_argument("--q28", action="store_true", help="include the Q28 reciprocal fork in the split candidate")
    parser.add_argument("--strict-drop", action="store_true", help="replay serial warm-table drop temporaries")
    parser.add_argument("--delayed-score", action="store_true",
                        help="compare eager Q42 and delayed Q43 scores using strict last-limb replay")
    parser.add_argument("--joint-attention", action="store_true",
                        help="model delayed RMS/repack into delayed score, Q28 and delayed value attention")
    args = parser.parse_args()
    if args.joint_attention:
        if args.return_census:
            parser.error("--joint-attention requires split HYBRID; --return-census is a separate diagnostic")
        args.split = args.q28 = True
    if args.split and args.return_census or args.q28 and not args.split:
        parser.error("--q28 requires --split; --return-census is a separate diagnostic")
    mode = dict(return_census=args.return_census, split=args.split, q28=args.q28,
                strict_drop=args.strict_drop or args.delayed_score or args.joint_attention)
    if args.joint_attention:
        mode["joint"] = True
    reports = []
    score_arms = (True,) if args.joint_attention else (False, True) if args.delayed_score else (False,)
    for phase in range(len(upstream.TWO_DECODE_SHAPES)):
        for delayed in score_arms:
            arm = dict(mode, delayed_score=delayed)
            for head in range(2):
                status = "conditional within modeled caps"
                try:
                    peak = reconstruct(phase, head, generated_events(phase, head, **arm), **arm)
                except CapExceeded as error:
                    peak, status = error.report, str(error)
                report = {"phase": phase, "head": head, "status": status, **asdict(peak)}
                if args.delayed_score or args.joint_attention:
                    prefix = [row for row in peak.site_peaks if row[0].ssa <= 25]
                    report.update(score="delayed Q43" if delayed else "eager Q42",
                                  packed_sha256=sha256(_attention_program(phase)).hexdigest(),
                                  score_prefix_towers=max(row[1] for row in prefix),
                                  score_prefix_scratch_bytes=max(row[3] for row in prefix),
                                  score_rotation_scratch_bytes=max(row[3] for row in prefix
                                                                   if row[0].action == "rotate"))
                if args.joint_attention:
                    report["retained_session_rms_audit_bytes"] = RMS_AUDIT_BYTES
                reports.append(report)
    parity_words = check_public_drop(generated_chunks(), ring=32, chunk_words=7)
    print(json.dumps({"evidence": "CPU model of pinned source lifetimes; no native measurements",
                      "mode": "modeled joint attention" if args.joint_attention
                      else "diagnostic return census" if args.return_census
                      else "strict split HYBRID" if args.split else "strict scratch",
                      "q28": args.q28,
                      "strict_drop": mode["strict_drop"],
                      "heads": reports, "parity_words": parity_words}, indent=2))


if __name__ == "__main__":
    main()
