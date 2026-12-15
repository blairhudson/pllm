"""Generated delayed Q54 input RMS: conditional stock HYBRID ownership model.

No OpenFHE operation runs here. The native evaluator defaults to eager drops.
This models its opt-in delayed schedule with a session-long rounding audit.
As in openfhe_q54_measurement, these are source-derived retained backings,
not allocator capacities, native peaks, or an upper bound on RSS. NTT and
encoder internals, vector overcapacity, metadata and allocator overhead need
native coverage before this split can qualify.
"""

from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import zip_longest
from struct import unpack_from

import numpy as np

from examples.benchmarks import openfhe_q54_execution_error_energy as energy
from examples.benchmarks import openfhe_q54_execution_error_qkv as qkv
from examples.benchmarks import openfhe_q54_execution_error_rms_events as drops
from examples.benchmarks import openfhe_q54_measurement as measurement

U = measurement.upstream
LIMB = measurement.LIMB_BYTES
MIB = measurement.MIB
# Audit owns two degree-sized int64 arrays even between phases. Reserve the
# same 16 KiB bookkeeping allowance as the parity observer, without assuming
# their workspaces alias. The allowance is a budget, not a measured peak.
RMS_AUDIT_BYTES = measurement.OBSERVER_BYTES
HYBRID = frozenset({"digits", "digit_copy", "digit_complement", "part_p", "basis_switch"})
ARITHMETIC = ((measurement.SCRATCH_KINDS - HYBRID) | measurement.RESERVATIONS.keys()
               | measurement.EVALUATOR_MINIMUM.keys() | {"pre_drop", "qkv_slots"})
KEY_COEFFICIENT_BYTES = 4 * (U.Q + U.P) * LIMB
NORM_KEYS = frozenset({0, *energy.KEYS})  # 0 identifies relinearization.
QKV_KEYS = frozenset({4, 32})
_SOURCE = (
    ("    void enter(KeyStage stage)", "    void finish()",
     "fb415403ded080dcd338a5ead6016f45e02a06e32c18d52e3d570dddb9dc4b17"),
    ("    void replace(const std::set<uint32_t>& desired)", "    static std::vector<int32_t> rotations",
     "d276ef898a1b48f286d4c0c6b4c0c0fa9087deff8571a2fdcb095b7b64471049"),
    ("    static std::vector<int32_t> rotations(KeyStage stage)", "    CryptoContext<DCRTPoly> context_;",
     "a708f04cd47170b847e89122cc207ba54320dfd491b46f5a793688b270f80063"),
    # The shared evaluator splits modeled attention products and rotations. Aligned
    # input RMS products still release the clone before stock relinearization.
    ("unsigned physical_rotation_count(", "bool admitted_rotation(",
     "ae3aeb5049d93549bae7f541f9bd1e542ef516f29f9a5ded88e1f1b331a0e3f4"),
    ("    ModeledAttentionOperands evaluate_modeled_projection(",
     "        for (const auto& tile : qkv) {",
     "13cab49de064b2de48f94f56c2faea69c57a966ed24f26a35acc47721656ccd7"),
    ("\nclass Q54ModeledProjection {", "\n};",
     "d92fbe6e15db35c34f1fc04a2fb14aca5805d932abf506c8aa8ce8da2141b261"),
)
_KEY_SOURCE = (
    ("std::vector<DCRTPoly> read_polynomials(", "void write_polynomials(",
     "8b14066f2f300c78b85bf53e811cc65959b31cfa68ff0f412f4708d2b44cf6b1"),
    ("lbcrypto::EvalKey<DCRTPoly> read_eval_key_record(", "void require_end_of_key_stream(",
     "b7a12228052967c316f7ddf93ce23f01110a33d319fdc92ea6635d605737a11b"),
    ("KeySpool::Key KeySpool::load(", "void KeySpool::close()",
     "2cf47622ee148032a9a0839a22c0c9d6f3919c98e6ad430b146d214c1fa85a7c"),
)


def _check_source(source, pins):
    for start, end, digest in pins:
        begin = source.find(start)
        finish = source.find(end, begin + len(start))
        if (source.count(start) != 1 or finish < 0
                or source.rfind("/*", 0, begin) > source.rfind("*/", 0, begin)
                or sha256(source[begin:finish].encode()).hexdigest() != digest):
            raise ValueError("provider RMS evaluation or key transition source differs")


@dataclass(frozen=True)
class Limits:
    shared: int
    arithmetic: int
    live: int


def _limits(quote):
    owners = quote["evaluation_owners"]
    limits = Limits(owners["key_import_or_hybrid_scratch"], owners["evaluator_arithmetic_scratch"],
                    owners["evaluator_live_coefficients"])
    if (LIMB != MIB or limits != Limits(296 * MIB, measurement.SCRATCH_CAP, 1268 * MIB)
            or limits.arithmetic != 416 * MIB
            or limits.shared != KEY_COEFFICIENT_BYTES
            or owners["installed_keys"] != 7 * limits.shared
            or quote["stage_coefficient_bytes"]["input_rms"] != limits.live
            or quote["key_spool"]["stage_key_counts"] != [[7, 2, 4, 6, 6]] * len(U.TWO_DECODE_SHAPES)):
        raise ValueError("existing Q54 reservations differ")
    return limits


@dataclass(frozen=True)
class Site:
    ssa: int
    stage: str
    step: int = 0
    state: tuple[int, int] = ()
    rotation: int = 0
    prime: int = 0


@dataclass(frozen=True)
class Event:
    site: Site
    action: str
    backing: int = 0
    kind: str = ""
    size: int = 0


def _check_event_types(event):
    if (type(event) is not Event or type(event.site) is not Site
            or type(event.action) is not str or type(event.kind) is not str):
        raise ValueError("invalid RMS event type")
    if type(event.backing) is not int:
        raise ValueError("invalid RMS backing ID")
    site = event.site
    if (type(site.stage) is not str or type(site.state) is not tuple
            or any(type(value) is not int for value in (event.size, site.ssa, site.step,
                                                        site.rotation, site.prime, *site.state))):
        raise ValueError("invalid RMS event size or site field type")


class _Trace:
    """Backing IDs persist across moves; an ID can group same-lifetime limbs."""

    def __init__(self):
        self.events = []
        self.site = Site(0, "norm_keys")

    def add(self, kind, size):
        identity = len(self.events) + 1
        self.events.append(Event(self.site, "allocate", identity, kind, size))
        return identity

    def retire(self, *identities):
        self.events.extend(Event(self.site, "retire", identity) for identity in identities)

    def publish(self, identities):
        self.events.extend(Event(self.site, "publish", identity) for identity in identities)

    def use(self, identities):
        self.events.extend(Event(self.site, "use", identity) for identity in identities)

    def mode(self, action):
        self.events.append(Event(self.site, action))


def _stock_switch(trace, q, ssa, *, rotate=False, step=0, prefix="", state=(), rotation=0):
    def site(stage):
        trace.site = Site(ssa, prefix + stage, step, state, rotation)

    minima = dict(measurement._switch_footprint(q, rotate=rotate))
    down = measurement._first_down_footprint(minima)
    qp = (q + U.P) * LIMB
    digits = []
    for start in range(0, q, measurement.Q_PER_PARTITION):
        site("digit_assembly")
        part = min(q - start, measurement.Q_PER_PARTITION) * LIMB
        partition = trace.add("digit_copy", part)
        complement = trace.add("digit_complement", qp - part)
        digits.append(trace.add("digits", qp))
        trace.retire(complement, partition)

    site("extended")
    permutation = (trace.add("permutation", minima["permutation"]),) if rotate else ()
    extended = tuple(trace.add("extended", qp) for _ in range(2))
    outputs = []
    for direction, component in zip(("first", "second"), extended, strict=True):
        site(f"{direction}_basis")
        transform = (trace.add("transform", minima["transform"]),) if rotate else ()
        part_p = trace.add("part_p", minima["part_p"])
        basis = trace.add("basis_switch", minima["basis_switch"])
        trace.retire(part_p)
        site(f"{direction}_fill")
        outputs.append(trace.add("mod_down", down["mod_down"] - LIMB))
        expression = trace.add("down_expression", down["down_expression"])
        outputs.append(trace.add("mod_down", LIMB))
        trace.retire(expression, basis, component, *transform)
        # Stock returns B before A: B's Q output survives A's complete down
        # and both digits survive both downs (no early split digit release).
    site("switch_return")
    trace.retire(*digits, *permutation)
    return tuple(outputs)


def _pair(trace, kind, q, *, drop):
    if not drop:
        return (trace.add(kind, 2 * q * LIMB),), ()
    # Both components start in scratch. A distinct tail survives each
    # component's serial drop expression; the body moves only after both.
    body = trace.add(kind, 2 * (q - 1) * LIMB)
    return (body,), tuple(trace.add("pre_drop", LIMB) for _ in range(2))


def _arithmetic(trace, owner, record, inputs, alignment, *, drop):
    ssa = owner.ssa
    op = record[0]
    q = owner.before.towers
    trace.site = Site(ssa, "operation")
    aligned = []
    pair = tails = ()
    if alignment:
        excess_backing = ()
        if op == 1:
            aligned.append(trace.add("alignment", 4 * q * LIMB))
            excess_backing = (trace.add("alignment_tail", 2 * (sum(inputs) - 2 * q) * LIMB),)
        elif op == 0:
            # EvalAdd clones the left result before cloning/adjusting right.
            pair, tails = _pair(trace, "operation_pair", q, drop=drop)
            excess = 2 * (inputs[0] - q) * LIMB
            if excess:
                excess_backing = (trace.add("add_left_tail", excess),)
            aligned.append(trace.add("alignment", 2 * inputs[1] * LIMB))
        else:
            raise ValueError("unexpected RMS operand alignment")
        for edge in alignment:
            trace.site = Site(ssa, f"align_{edge.edge}")
            trace.retire(trace.add("drop", LIMB))
        trace.retire(*excess_backing)
    trace.site = Site(ssa, "convolution" if op == 1 else "operation")
    encoding = (trace.add("encoding", q * LIMB),) if op in (3, 6) else ()
    if not pair:
        pair, tails = _pair(trace, "product_pair" if op == 1 else "operation_pair", q, drop=drop)
    if op == 1:
        third = trace.add("product", q * LIMB)
        # FLEXIBLEAUTO alignment clones belong to the unkeyed multiply, not
        # to KeySwitchCore. Original SSA operands still belong to the caller.
        trace.retire(*aligned)
        switched = _stock_switch(trace, q, ssa)
        trace.site = Site(ssa, "relinearize")
        trace.retire(third, *switched)
    else:
        trace.retire(*aligned, *encoding)
    return pair, tails


@dataclass(frozen=True)
class Bridge:
    tables: tuple[tuple[bool, ...], ...]
    gamma_prime: int
    dense_prime: int
    dense_cap: int


def _check_bridge_tables(tables):
    # All 1024 diagonals in both tiles are populated in each sealed 4/1/1
    # phase. Check the generated wires and replay inputs against this same
    # coverage contract; matching caller events cannot bless a sparse mask.
    if (type(tables) is not tuple or len(tables) != qkv.TILES
            or any(type(row) is not tuple or len(row) != qkv.WIDTH
                   or any(bit is not True for bit in row) for row in tables)):
        raise ValueError("QKV bridge tables differ from generated diagonal coverage")


def _bridge(phase, table, dense_cap):
    _, gamma, dense = qkv._profiles()
    rows, _ = phase
    U._audit_qkv_wire(table, rows)
    if dense_cap != (2 * (11 * U.RMS_TOWERS + U.QKV_TOWERS) + U.RMS_TOWERS) * LIMB:
        raise ValueError("existing Q54 dense coefficient reservation differs")
    diagonals = np.frombuffer(table, "<f8", count=qkv.TILES * qkv.WIDTH**2 * rows)
    active = diagonals.reshape(qkv.TILES, qkv.WIDTH, qkv.WIDTH * rows).any(axis=2)
    tables = tuple(tuple(map(bool, row)) for row in active)
    _check_bridge_tables(tables)
    return Bridge(tables, gamma.prime, dense.prime, dense_cap)


def _bridge_events(trace, ssa, raw, bridge):
    _check_bridge_tables(bridge.tables)
    arm = qkv.RAW
    qkv._check_arm(arm)
    if arm.baby_state != (46, 2) or arm.baby_step not in QKV_KEYS or arm.giant_step not in QKV_KEYS:
        raise ValueError("wrong raw QKV bridge state or installed key")
    _, gamma, dense = qkv._profiles()
    if (bridge.gamma_prime, bridge.dense_prime) != (gamma.prime, dense.prime):
        raise ValueError("wrong QKV drop prime")
    trace.site = Site(ssa, "qkv_enter", state=arm.baby_state)
    # The centered check uses the otherwise idle parity arena reservation.
    fixed = {kind: trace.add(kind, size) for kind, size in measurement.RESERVATIONS.items()}

    def drop(owner, stage, index, state, prime):
        trace.site = Site(ssa, stage + "_centered_check", index, state, prime=prime)
        trace.use((fixed["observer"], owner[-1]))
        for component, tail in enumerate(owner[-2:]):
            trace.site = Site(ssa, stage, 2 * index + component, state, prime=prime)
            trace.retire(trace.add("drop", LIMB), tail)
        return owner[:-2]

    # project() consumes gamma. Only its successor survives raw across a drop.
    babies = []
    for baby in range(qkv.BABIES):
        successor = ()
        if baby + 1 < qkv.BABIES:
            trace.site = Site(ssa, "qkv_baby_input", baby + 1, arm.baby_state, arm.baby_step)
            trace.use(raw)
            output = _stock_switch(trace, arm.baby_state[0], ssa, rotate=True, step=baby + 1,
                                   prefix="qkv_baby_", state=arm.baby_state, rotation=arm.baby_step)
            successor = (*output[::2], *output[1::2])
            trace.site = Site(ssa, "qkv_baby_publish", baby + 1, arm.baby_state)
            trace.publish(successor)
        babies.append(drop(raw, "qkv_baby_drop", baby, arm.baby_state, bridge.gamma_prime))
        raw = successor
    trace.site = Site(ssa, "qkv_dense_enter", state=(45, 1))
    slots = trace.add("qkv_slots", U.SLOTS * 8)
    q, _ = arm.giant_state
    tiles = []
    for tile, active in enumerate(bridge.tables):
        accum = ()
        for giant in reversed(range(qkv.GIANTS)):
            index = tile * qkv.GIANTS + giant
            if accum:
                trace.site = Site(ssa, "qkv_giant_input", index, arm.giant_state, arm.giant_step)
                trace.use(accum)
                output = _stock_switch(trace, q, ssa, rotate=True, step=index,
                                       prefix="qkv_giant_", state=arm.giant_state, rotation=arm.giant_step)
                trace.site = Site(ssa, "qkv_giant_replace", index, arm.giant_state)
                trace.retire(*accum)
                accum = (*output[::2], *output[1::2])
                trace.publish(accum)
            for baby in range(qkv.BABIES):
                diagonal = giant * qkv.BABIES + baby
                if not active[diagonal]:
                    continue
                trace.site = Site(ssa, "qkv_term", tile * qkv.WIDTH + diagonal, arm.giant_state)
                trace.use(babies[baby])
                encoding = trace.add("encoding", q * LIMB)
                trace.use((encoding,))
                body, tails = _pair(trace, "operation_pair", q, drop=True)
                term = body + tails
                trace.retire(encoding)
                if accum:
                    trace.site = Site(ssa, "qkv_accumulate", tile * qkv.WIDTH + diagonal, arm.giant_state)
                    trace.use(accum + term)
                    trace.retire(*term)  # Equal-scale EvalAddInPlace retains sum.
                else:
                    accum = term
                    trace.publish(accum)
        if not accum:
            raise ValueError("missing generated QKV accumulation")
        tiles.append(drop(accum, "qkv_tile_drop", tile, arm.giant_state, bridge.dense_prime))
    trace.site = Site(ssa, "qkv_dense_last_use")
    for baby in babies:
        trace.retire(*baby)
    for tile, old in enumerate(tiles):
        trace.site = Site(ssa, "qkv_bias", tile, (q - 1, 1))
        bias_slots = trace.add("qkv_slots", U.SLOTS * 8)
        encoding = trace.add("encoding", (q - 1) * LIMB)
        trace.retire(bias_slots)
        trace.use(old + (encoding,))
        trace.retire(encoding)
    trace.site = Site(ssa, "qkv_exit")
    trace.retire(slots, *fixed.values())
    for tile, body in enumerate(tiles):
        trace.site = Site(ssa, "qkv_return", tile, (44, 1))
        trace.use(body)


def _events(records, ledger, ordered_drops, *, bridge=None):
    trace = _Trace()
    # Charge the quote's maximal single streamed import at Norm entry.
    # Installed keys have their own reservation. This is a reservation
    # witness, not a census of key loads across phases.
    trace.mode("import")
    trace.retire(trace.add("key_import", KEY_COEFFICIENT_BYTES))
    trace.site = Site(0, "enter")
    trace.mode("evaluate")
    # Same uint32_t and shared_ptr assumptions as the attention experiment,
    # with the RMS evaluator's reserve extent rather than attention's.
    count = len(ledger.owners)
    vectors = {"uses_vector": count * 4, "values_vector": count * 16}
    fixed = tuple(trace.add(kind, size) for kind, size in (measurement.RESERVATIONS | vectors).items())
    live = {0: (trace.add("payload", 2 * ledger.owners[0].after.towers * LIMB),)}
    output_drops = {event.ssa for event in ordered_drops if event.edge == "output"}
    # Sensitivity ends after the gamma product. The terminal bias/mask
    # multiply and its drop still execute and need backing coverage.
    terminal = drops.OUTPUT + 1
    if len(records) != terminal or records[-1] != (3, drops.OUTPUT, 0):
        raise ValueError("unexpected RMS terminal drop")
    output_drops.add(terminal)
    for owner, record in zip(ledger.owners[1:], records, strict=True):
        ssa = owner.ssa
        op, _, rhs = record
        deps = energy._dependencies(record)
        inputs = tuple(ledger.owners[i].after.towers for i in deps)
        drop = ssa in output_drops
        if owner.after.towers != owner.before.towers - int(drop) or not set(deps) <= live.keys():
            raise ValueError("RMS drop or backing lifetime differs")
        if op == 5:
            if drop:
                raise ValueError("unexpected drop of a rotation result")
            pair, tails = (), ()
            for step, rotation in enumerate(U.ROTATION_CHAINS.get(rhs, (rhs,))):
                if rotation not in energy.KEYS:
                    raise ValueError("RMS switch requires an uninstalled rotation")
                successor = _stock_switch(trace, owner.before.towers, ssa, rotate=True, step=step)
                # Assignment to the caller's result follows switch return.
                trace.retire(*pair)
                pair = successor
        else:
            alignment = tuple(e for e in ordered_drops if e.ssa == ssa and e.edge != "output")
            pair, tails = _arithmetic(trace, owner, record, inputs, alignment, drop=drop)
        if bridge is not None and ssa == terminal:
            if (owner.before.towers, owner.before.degree, owner.after.towers, owner.after.degree) != (46, 2, 45, 1):
                raise ValueError("wrong RMS raw bridge boundary")
            pair += tails
        else:
            for component, tail in enumerate(tails):
                trace.site = Site(ssa, "drop", component)
                trace.retire(trace.add("drop", LIMB), tail)
        trace.site = Site(ssa, "publish")
        if bridge is not None and ssa == terminal:
            trace.site = Site(ssa, "raw_publish", state=qkv.RAW.baby_state)
        trace.publish(pair)
        live[ssa] = pair
        trace.site = Site(ssa, "last_use")
        for dep in dict.fromkeys(deps):
            if ledger.owners[dep].last == ssa:
                trace.retire(*live.pop(dep))
    if live.keys() != {len(records)}:
        raise ValueError("unexpected RMS terminal owners")
    trace.site = Site(len(records), "handoff")
    trace.retire(*fixed)
    trace.site = Site(len(records), "qkv_keys")
    # The normalized pair stays live. QKV's rotations are already installed,
    # so replace() only retires the five Norm-only keys at this handoff.
    if bridge is not None:
        trace.site = Site(len(records), "qkv_keys", state=qkv.RAW.baby_state)
        trace.mode("handoff")
        _bridge_events(trace, terminal, live.pop(terminal), bridge)
    trace.mode("finish")
    return tuple(trace.events)


@dataclass(frozen=True)
class Bytes:
    live: int = 0
    arithmetic: int = 0
    hybrid: int = 0
    key_import: int = 0
    dense_coefficients: int = 0

    @property
    def strict_scratch(self):
        return self.arithmetic + self.hybrid


@dataclass(frozen=True)
class Result:
    phase: tuple[int, int]
    relinearizations: tuple[tuple[int, int], ...]
    strict_fits: bool
    split_fits: bool
    peaks: Bytes
    strict_peak: int
    site_peaks: tuple[tuple[Site, Bytes], ...]  # independent per-bucket maxima
    qkv_retained_keys: tuple[int, ...]
    qkv_retired_keys: tuple[int, ...]
    qkv_imported_keys: tuple[int, ...]


def _bucket(kind):
    if kind == "payload":
        return "live"
    if kind in HYBRID:
        return "hybrid"
    if kind in ARITHMETIC:
        return "arithmetic"
    if kind == "key_import":
        return "key_import"
    raise ValueError("unclassified RMS backing")


def _maxima(left, right):
    return Bytes(max(left.live, right.live), max(left.arithmetic, right.arithmetic),
                 max(left.hybrid, right.hybrid), max(left.key_import, right.key_import),
                 max(left.dense_coefficients, right.dense_coefficients))


def _census(events):
    live = {}
    totals = dict.fromkeys(("live", "arithmetic", "hybrid", "key_import"), 0)
    sites = {}
    peaks = Bytes()
    strict = 0
    mode = None
    sequence = 0
    transitions = ("import", "evaluate", "finish")
    handoff = False
    dense_work = 0
    dense_kinds = {"mod_down", "operation_pair", "pre_drop", "encoding"}
    returned = defaultdict(list)
    seen = set()
    for event in events:
        _check_event_types(event)
        if event.action == "allocate":
            if (event.backing in seen or event.size <= 0 or event.backing <= 0
                    or mode in (None, "finish")):
                raise ValueError("invalid RMS backing birth")
            bucket = _bucket(event.kind)
            if (bucket == "key_import") != (mode == "import"):
                raise ValueError("key import and evaluation scratch must be exclusive")
            seen.add(event.backing)
            live[event.backing] = (event.kind, event.size)
            totals[bucket] += event.size
            if event.kind in dense_kinds:
                dense_work += event.size
        elif event.action in ("retire", "publish"):
            if event.backing not in live:
                raise ValueError("unknown or retired RMS backing")
            kind, size = live.pop(event.backing)
            totals[_bucket(kind)] -= size
            if kind in dense_kinds:
                dense_work -= size
            if event.action == "publish":
                allowed_tail = kind == "pre_drop" and (handoff or event.site.stage == "raw_publish")
                if mode != "evaluate" or (kind not in {"product_pair", "operation_pair", "mod_down"}
                                           and not allowed_tail):
                    raise ValueError("unsupported RMS backing transfer")
                live[event.backing] = ("payload", size)
                totals["live"] += size
        elif event.action == "handoff":
            if handoff or mode != "evaluate" or any(totals[k] for k in ("hybrid", "key_import", "arithmetic")):
                raise ValueError("invalid raw QKV handoff")
            handoff = True
        elif event.action == "use":
            kind, _ = live.get(event.backing, ("", 0))
            if not handoff or not (kind == "payload"
                                   or (kind == "observer" and event.site.stage.endswith("_centered_check"))
                                   or (kind == "encoding" and event.site.stage in {"qkv_term", "qkv_bias"})
                                   or (kind in {"operation_pair", "pre_drop"} and event.site.stage == "qkv_accumulate")):
                raise ValueError("QKV use lacks an owned operand backing")
            if event.site.stage == "qkv_return":
                returned[event.site.step].append(event.backing)
        else:
            if (sequence >= len(transitions) or event.action != transitions[sequence]
                    or any(totals[k] for k in ("hybrid", "key_import", "arithmetic"))):
                raise ValueError("invalid RMS transition or overlapping key import and evaluation scratch")
            mode = event.action
            sequence += 1
        # Compare the dense quote against coefficients across ownership
        # buckets (including an encoding and ciphertext results in scratch).
        # The shared switch work and byte-sized slot buffer are charged to
        # their own scratch reservations, not this coefficient subtotal.
        # The session already owns Audit before Norm key import and still
        # owns it after the QKV return. Only stage-local scratch must drain
        # on transitions. Charge the audit once in every simultaneous sum.
        usage = Bytes(totals["live"], totals["arithmetic"] + RMS_AUDIT_BYTES,
                      totals["hybrid"], totals["key_import"],
                      totals["live"] + dense_work if handoff else 0)
        peaks = _maxima(peaks, usage)
        strict = max(strict, usage.strict_scratch)
        sites[event.site] = _maxima(sites.get(event.site, Bytes()), usage)
    if mode != "finish" or not live or any(kind != "payload" for kind, _ in live.values()):
        raise ValueError("incomplete RMS scratch replay")
    if handoff and (set(returned) != set(range(qkv.TILES))
                    or sorted(i for ids in returned.values() for i in ids) != sorted(live)
                    or any(sum(live[i][1] for i in ids) != 2 * U.QKV_TOWERS * LIMB for ids in returned.values())):
        raise ValueError("wrong QKV output ownership")
    return peaks, strict, tuple(sites.items())


def _replay(phase, records, ledger, ordered_drops, limits, supplied=None, *, bridge=None):
    expected = _events(records, ledger, ordered_drops, bridge=bridge)
    if supplied is not None:
        for want, got in zip_longest(expected, supplied):
            if got is not None:
                _check_event_types(got)
            if got is None or want is None or want != got:
                raise ValueError("RMS backing lifetime/order or transition differs from generated plan")
    peaks, strict, site_peaks = _census(expected)
    shared_fit = max(peaks.hybrid, peaks.key_import) <= limits.shared
    live_fit = peaks.live <= limits.live and (bridge is None or peaks.dense_coefficients <= bridge.dense_cap)
    return Result(phase, tuple((owner.ssa, owner.before.towers)
                               for owner, record in zip(ledger.owners[1:], records, strict=True) if record[0] == 1),
                   live_fit and peaks.key_import <= limits.shared and strict <= limits.arithmetic,
                   live_fit and shared_fit and peaks.arithmetic <= limits.arithmetic,
                   peaks, strict, site_peaks, tuple(sorted(NORM_KEYS & QKV_KEYS)),
                   tuple(sorted(NORM_KEYS - QKV_KEYS)), tuple(sorted(QKV_KEYS - NORM_KEYS)))


def _inputs(*, bridge=False):
    energy._check_provider()
    provider = energy.base._PROVIDER
    _check_source(provider.read_text(), _SOURCE)
    _check_source(provider.with_name("eval_key_ingress.cpp").read_text(), _KEY_SOURCE)
    candidate = U._checked_generated_candidate(*U._generated_composition_operands())
    quote = U._sealed_continuation_quote(candidate)
    limits = _limits(quote)
    if bridge:
        qkv._check_source(provider.read_text())
    public = energy.parameters.public_profile()
    phases = []
    for i, (phase, (source, plan, table, *_)) in enumerate(zip(U.TWO_DECODE_SHAPES, candidate.phases, strict=True)):
        if (sha256(plan).hexdigest() != energy.PLAN_PINS[i]
                or sha256(source.tobytes()).hexdigest() != energy.INPUT_PINS[i]):
            raise ValueError("generated RMS phase or packed wire differs")
        records = tuple(unpack_from("<HHH", record) for record in U._audit_packed_wire(plan, "RMS scratch"))
        states = energy._states(records, public, (energy.CUT,))
        ledger = energy._ledger(records, states, energy._last_uses(records))
        schedule = (phase, records, ledger, drops._event_schedule(phase, records, public), limits)
        phases.append((schedule, _bridge(phase, table, quote["stage_coefficient_bytes"]["qkv_dense"]))
                      if bridge else schedule)
    return tuple(phases)


def compare(*, bridge=False):
    """Check all generated phases against unchanged quote reservations."""
    if bridge:
        return tuple(_replay(*phase, bridge=dense) for phase, dense in _inputs(bridge=True))
    return tuple(_replay(*phase) for phase in _inputs())


def main():
    print(f"Session RMS audit: {RMS_AUDIT_BYTES} B included in arithmetic at every site.")
    for result in compare():
        print(f"{result.phase}: {len(result.relinearizations)} relinearizations; "
              f"strict={result.strict_peak / MIB:.6f} MiB fit={result.strict_fits}; "
              f"split fit={result.split_fits} (live={result.peaks.live / MIB:g}, "
              f"arithmetic={result.peaks.arithmetic / MIB:.6f}, "
              f"HYBRID={result.peaks.hybrid / MIB:g}, import reservation={result.peaks.key_import / MIB:g} MiB)")
        sites = dict(result.site_peaks)
        print(f"  SSA 7 first/second fill arithmetic: "
              f"{sites[Site(7, 'first_fill')].arithmetic / MIB:.6f}/"
              f"{sites[Site(7, 'second_fill')].arithmetic / MIB:.6f} MiB; "
              f"SSA 56 held/published live coefficients: "
               f"{sites[Site(56, 'first_fill')].live / MIB:g}/{sites[Site(56, 'publish')].live / MIB:g} MiB")
        print(f"  Norm → QKV keys: retained rotations {result.qkv_retained_keys}, "
              f"retired {len(result.qkv_retired_keys)}, imported {len(result.qkv_imported_keys)}")
    for result in compare(bridge=True):
        dense = [usage for site, usage in result.site_peaks if site.stage.startswith("qkv_")]
        print(f"{result.phase} raw QKV bridge: strict fit={result.strict_fits}, split fit={result.split_fits}; "
              f"QKV live={max(b.live for b in dense) / MIB:g}, "
               f"coefficient peak={result.peaks.dense_coefficients / MIB:g}, "
              f"arithmetic={max(b.arithmetic for b in dense) / MIB:.6f}, "
              f"HYBRID={max(b.hybrid for b in dense) / MIB:g} MiB")
    print("Conditional CPU retained-backing model; native schedule, accounting and fit unverified.")


if __name__ == "__main__":
    main()
