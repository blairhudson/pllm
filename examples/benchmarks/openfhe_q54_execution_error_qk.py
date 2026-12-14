"""Conditional generated Q54 Q/K ingress certificate (CPU only).

The proposed route masks the selected post-bias lane at Q44 before every
repack rotation. Eager K drops each append and retains canonical Q43 state;
deferred K retains raw scale-degree-two Q44 and drops a copy at score use.
Both consume identical clear Q43 score layouts. This is a decrypted-polynomial
bound, not a native implementation, evaluator measurement, or session claim.

Inherit the finite RMS/QKV encoding, fresh (2^-29), secret sup (4096),
HYBRID key coefficient (39) and centered remainder hypotheses. The 34 RMS
drops use |r0|, |r1| <= 500 and the repack drops use |r0| <= N/2, |r1| <= 500,
all at every root. At the RMS first-order sites, Cauchy–Schwarz uses the
secret L2 cap on each exact folded projection support. The probability
interpretation applies only to this term under IID uniform ternary.
"""

from dataclasses import dataclass
from fractions import Fraction as F
from hashlib import sha256
from math import ceil, isqrt, prod

import numpy as np

from examples.benchmarks import openfhe_q54_execution_error_rms_joint as joint
from examples.benchmarks import openfhe_q54_execution_error_rms_tail as tail
from examples.benchmarks import openfhe_q54_execution_error_score as score


QKV, U, require = joint.qkv, joint.U, joint.require
REPACK, WRAP = joint.repack, joint.qkv.wrap
_add, _mul, _up, _roll = QKV._sum, QKV._mul, QKV._bound, QKV._roll
N, ORBIT, PERIOD, ROWS = QKV.N, QKV.ORBIT, QKV.PERIOD, QKV.ROWS
STRIDE, HALF, E = REPACK.STRIDE, REPACK.HALF, QKV.E
CAP = 500
SECRET_CAP = 10163
QUERY_GATE, KEY_GATE = F("2.5e-6"), F("5.5e-6")
COMMON_GATE = F("4.10e-6")
MATCHED_TARGET_BITS = 40
LANES = ("Q0", "Q1", "K", "V")


@dataclass(frozen=True)
class DenseCharges:
    raw_baby: F
    raw_giant: F
    gamma_drop: F
    diagonal_encoding: F
    output_drop_and_bias: F
    physical_drift: F
    fresh: F
    centered_c0: F
    matched_c1: F
    gamma_encoding: F
    diagonal_cross: F
    residual: F

    @property
    def total(self):
        return sum(vars(self).values())


@dataclass(frozen=True)
class Operand:
    name: str
    source_slots: int
    live_slots: int
    masks: int
    switches: int
    weighted_r1_cap: F
    source_extent: F
    all_root_source_error: F
    dense: DenseCharges
    mask_leak: F
    repack_switch: F
    repack_drift: F
    drop: F
    dense_wrap_bits: int
    wrap: tuple[WRAP.Check, ...]

    @property
    def live_error(self):
        return self.dense.total + self.repack_drift

    @property
    def padding_error(self):
        return self.mask_leak + self.repack_switch + self.drop

    @property
    def radius(self):
        return self.live_error + self.padding_error


@dataclass(frozen=True)
class ResidentKey:
    live_slots: int
    live_error: F
    mask_leak: F
    repack_switch: F
    eager_drop: F
    deferred_drop: F
    wrap: tuple[WRAP.Check, ...]

    @property
    def eager_radius(self):
        return self.live_error + self.mask_leak + self.repack_switch + self.eager_drop

    @property
    def deferred_radius(self):
        return self.live_error + self.mask_leak + self.repack_switch + self.deferred_drop


@dataclass(frozen=True)
class Phase:
    rows: int
    prefix: int
    queries: tuple[Operand, Operand]
    key_append: Operand
    key: ResidentKey
    rms_wrap_bits: int


@dataclass(frozen=True)
class SupportAudit:
    distinct_by_lane: tuple[int, int, int, int]
    distinct_union: int
    roots_per_support: int
    failure_bits_lower: F


@dataclass(frozen=True)
class Replay:
    secret_cap: F
    phases: tuple[Phase, ...]
    supports: SupportAudit

    @property
    def query_radius(self):
        return max(q.radius for phase in self.phases for q in phase.queries)

    @property
    def eager_key_radius(self):
        return max(phase.key.eager_radius for phase in self.phases)

    @property
    def deferred_key_radius(self):
        return max(phase.key.deferred_radius for phase in self.phases)

    @property
    def eager_passes(self):
        return self.query_radius <= QUERY_GATE and self.eager_key_radius <= KEY_GATE

    @property
    def deferred_passes(self):
        return self.query_radius <= QUERY_GATE and self.deferred_key_radius <= KEY_GATE

    @property
    def min_wrap_bits(self):
        checks = []
        for phase in self.phases:
            checks.append(phase.rms_wrap_bits)
            for operand in (*phase.queries, phase.key_append):
                checks.append(operand.dense_wrap_bits)
                checks.extend(check.headroom for check in operand.wrap)
            checks.extend(check.headroom for check in phase.key.wrap)
        return min(checks)


@dataclass(frozen=True)
class Integrated:
    qk: Replay
    selected_v_radius: F
    resident_v_radii: tuple[F, ...]
    sweep: WRAP.IntegratedSweep
    min_wrap_bits: int

    @property
    def selected_v_passes(self):
        return self.selected_v_radius <= QKV.V_GATE

    @property
    def upstream_passes(self):
        return (self.qk.eager_passes and self.selected_v_passes
                and max(self.resident_v_radii) <= REPACK.GATE)

    @property
    def worst_row(self):
        return max(self.sweep.rows, key=lambda row: row.bound)

    @property
    def rows_pass(self):
        return self.worst_row.bound <= score.window.GATE

    @property
    def passes(self):
        return (self.upstream_passes and self.rows_pass and self.min_wrap_bits >= 0
                and self.qk.supports.failure_bits_lower >= MATCHED_TARGET_BITS)


def _phase_wires(index, shape, wires):
    source, plan, table, attention, _ = wires
    energy = joint.drops.energy
    require(shape == U.TWO_DECODE_SHAPES[index]
            and sha256(source.tobytes()).hexdigest() == energy.INPUT_PINS[index]
            and sha256(plan).hexdigest() == energy.PLAN_PINS[index]
            and sha256(attention).hexdigest() == U._DELAYED_VALUE_PROGRAMS[index],
            "wrong generated Q/K input, RMS or score phase pin")
    return source, plan, table


def _profile(public):
    q, p = (tuple(prime for prime, _ in basis) for basis in (public.q, public.p))
    source = public.scale(44)
    drop = QKV.Drop(44, source**2, q[43], public.scale(43), QKV.binary64(public.big(44) / q[43]),
                    prod(q[:44]), prod(q[:43]))
    require((U.QKV_TOWERS, U.SCORE_TOWERS, len(p), CAP) == (44, 43, 20, QKV.CAP)
            and drop.metadata_after == drop.scale and drop.gain - 1 == public.product_drift(44),
            "wrong Q/K source, product or score metadata")
    # Generic unsigned P lift at ALL roots: no centered-switch hypothesis
    # needed for repack. The absolute numerator is divided by q44*A43.
    return drop, WRAP._switch_numerator(q[:44], p)


def _extent(values):
    return F(float(np.abs(values).max()))


def _tile(rows, box, diagonals, bias, weights, biases, pins):
    """Check every encoded weight, bias and padding lane against the projection."""
    channels = 8 * np.arange(U.FEATURES)
    expected = np.zeros((QKV.WIDTH, QKV.WIDTH, rows))
    expected_bias = np.zeros((QKV.WIDTH, ROWS))
    clear = np.zeros((2, QKV.WIDTH, ROWS))
    pre_bias = np.zeros_like(clear)
    for lane, (w, b, pin) in enumerate(zip(weights, biases, pins, strict=True)):
        expected[channels + lane, :U.HIDDEN] = w.transpose(1, 2, 0)
        expected_bias[channels + lane, :rows] = b.T
        for row in range(rows):
            x = tuple(v.reshape(QKV.WIDTH, ROWS)[:U.HIDDEN, row][None] for v in box)
            pre_bias[:, channels + lane, row] = np.asarray(U._dot(*x, w[row], np.zeros(U.FEATURES)))[:, 0]
            clear[:, channels + lane, row] = np.asarray(U._dot(*x, w[row], b[row]))[:, 0]
        require(np.array_equal(clear[:, channels + lane, :rows].transpose(0, 2, 1), pin),
                "wrong Q/K folded clear endpoints")
    require(np.array_equal(bias, expected_bias.ravel()), "wrong Q/K bias or padding")
    destinations = np.arange(QKV.WIDTH)
    for offset, diagonal in enumerate(diagonals):
        giant = offset // QKV.BABIES
        columns = (destinations + offset) % QKV.WIDTH
        wire = (destinations + giant * QKV.BABIES) % QKV.WIDTH
        require(np.array_equal(diagonal[wire], expected[destinations, columns]),
                "wrong Q/K folded diagonal or padding")
    return clear.reshape(2, PERIOD), pre_bias.reshape(2, PERIOD)


def _raw_charges(box, diagonals, pre_bias, gamma, output, switches):
    """Split the raw QKV affine envelope, retaining physical switch routes."""
    babies, giant_error = switches
    deltas = np.abs(box).max(axis=0)
    mass, encoder = np.zeros(PERIOD), np.zeros(PERIOD)
    baby_error = np.zeros(ORBIT)
    for offset, diagonal in enumerate(diagonals):
        giant, baby = divmod(offset, QKV.BABIES)
        padded = np.zeros((QKV.WIDTH, ROWS))
        padded[:, :diagonal.shape[1]] = diagonal
        shift = giant * QKV.GIANT_STEP
        routed = _roll(abs(padded.ravel()), shift)
        mass = _add(mass, routed)
        encoder = _add(encoder, _roll(deltas, ROWS * offset))
        if baby:
            encoded = np.tile(_add(routed, _up(E)), ORBIT // PERIOD)
            baby_error = _add(baby_error, _mul(encoded, _roll(babies[baby], shift)))
    gain = gamma.gain * output.gain
    mass = np.tile(_add(mass, _up(QKV.WIDTH * E)), ORBIT // PERIOD)
    terms = (_mul(_up(output.gain), baby_error), _mul(_up(output.gain), giant_error),
             _mul(_up(output.gain * gamma.error), mass),
             np.tile(_mul(_up(gain * E), encoder), ORBIT // PERIOD),
             np.full(ORBIT, _up(output.error + E)),
             np.tile(_mul(_up(abs(gain - 1)), np.abs(pre_bias).max(axis=0)), ORBIT // PERIOD))
    # Independent finite RMS all-root disk, including inactive rows, feature
    # padding and V lanes on the KV tile. Do not use the selected Q/K bound here.
    all_root_error = sum(map(_extent, terms)) + gain * joint.POST_GAMMA * _extent(mass)
    return terms, all_root_error


def _route_inputs(rows, prefix, head, slots):
    query = head is not None
    lane = head if query else 0
    if query:
        dest = np.arange(STRIDE)
        row = dest % ROWS
        token = (dest // ROWS + row) % (STRIDE // ROWS)
        active = (row < rows) & (token <= prefix - rows + row)
        dest, row = dest[active], row[active]
    else:
        dest, row = REPACK._destination(rows, prefix)
    offsets = STRIDE + row - dest
    bases = slots[(slots % PERIOD < HALF) & (slots % STRIDE == 0)]
    masks = {}
    expected = np.zeros(ORBIT, dtype=np.int64)
    for offset in sorted(set(map(int, offsets))):
        idx = offsets == offset
        at = (bases[:, None] + dest[idx] + offset + ROWS * lane - STRIDE) % ORBIT
        require(np.array_equal(at, bases[:, None] + ROWS * lane + row[idx]),
                "wrong source-side Q/K lane or replica")
        masks[offset] = at.ravel()
        expected[(bases[:, None] + dest[idx]).ravel()] = at.ravel() + 1
    selected = ((slots % PERIOD < HALF) & (slots % STRIDE >= ROWS * lane)
                & (slots % STRIDE < ROWS * lane + rows))
    require(np.array_equal(np.unique(np.concatenate(tuple(masks.values()))), slots[selected]),
            "wrong active Q/K source coverage")
    return masks, expected, selected


def _physical_support(dest, slots):
    channels = (dest // ROWS + slots) % QKV.WIDTH
    return (dest + ROWS * slots[channels < U.HIDDEN]) % ORBIT


def _record_supports(destinations, roots, mates, supports):
    offsets = np.arange(QKV.WIDTH)
    features = np.arange(U.HIDDEN)
    for value in destinations:
        dest = int(value)
        support = _physical_support(dest, offsets)
        channel = (dest % PERIOD) // ROWS
        reference = (dest // PERIOD * PERIOD + ROWS * features
                     + (features < channel) * PERIOD + dest % ROWS) % ORBIT
        exponents = roots[support]
        require(len(support) == U.HIDDEN
                and np.array_equal(support, reference[np.argsort((features - channel) % QKV.WIDTH)])
                and np.array_equal(mates[support], 2 * N - exponents),
                "wrong Q/K matched support or conjugate route")
        key = np.sort(exponents).astype("<i8", copy=False).tobytes()
        require(supports.setdefault(key, dest % ROWS) == dest % ROWS,
                "Q/K matched support crossed rows")


def _support_audit(supports, cap):
    counts = tuple(len(supports[name]) for name in LANES)
    require(counts == (tail.DISTINCT,) * len(LANES)
            and supports["Q0"] == supports["K"] and supports["Q1"] == supports["V"]
            and supports["K"].keys().isdisjoint(supports["V"]),
            "wrong Q/K/V matched support union")
    distinct = len(supports["K"]) + len(supports["V"])
    # The tail helper already charges the pinned V union (2^12). Q/K adds
    # exactly one bit because Q0 shares K's supports and Q1 shares V's.
    require(distinct == 2 * tail.DISTINCT, "wrong Q/K matched union factor")
    return SupportAudit(counts, distinct, U.HIDDEN, max(F(0), tail.chernoff_bits(cap)[0] - 1))


def _selected_charges(terms, selected, weights, gamma_words, finite, derivative, gain, cap):
    matrix = weights.reshape(-1, U.HIDDEN)
    h1, w1 = map(max, zip(*joint._l1_norms(matrix, gamma_words), strict=True))
    gamma = tuple(F(float(value)) for value in gamma_words)
    square = max(sum((F(float(value)) * g)**2 for value, g in zip(row, gamma, strict=True)) for row in matrix)
    # Exact directed square root; integer comparison decides the last unit.
    scaled = square * 10**18
    root = isqrt(scaled.numerator // scaled.denominator)
    weighted = CAP * F(root + (root**2 < scaled), 10**9)
    first_order = gain * derivative / joint.UNIT
    residual = finite.projected_b71 / (finite.weight_gamma_mass * gain)
    charges = DenseCharges(*(_extent(term[selected]) for term in terms),
                           gain * finite.active.fresh_linear * h1,
                           first_order * CAP * h1, first_order * weighted * cap,
                           gain * E * joint.GAMMA_INPUT * w1,
                           gain * QKV.WIDTH * E * joint.POST_GAMMA,
                           gain * residual * h1)
    return charges, weighted


def _check(trace, prefix, head, state, level, modulus, scale, clear, error):
    trace.append(WRAP._strict_check(prefix, head, 0, state, level, modulus, scale, clear, error))


def _repack(rows, prefix, head, masks, expected, selected, clear, pin, dense, weighted,
            global_error, dense_wrap_bits, source_scale, transition, switch):
    query = head is not None
    weight = F(1, 16 if query else 8)
    source_extent = _extent(clear)
    live_extent = weight * _extent(clear[:, selected[:PERIOD]])
    extent = source_extent + global_error
    shift = ROWS * (head or 0)
    trace = []
    product_scale = transition.product
    raw_live = weight * dense.total
    _check(trace, prefix, head, "QKV source", 44, transition.modulus, source_scale, source_extent, global_error)

    def check(state, term):
        error = raw_live + term.masks * E * extent + term.switches * switch / product_scale
        _check(trace, prefix, head, state, 44, transition.modulus, product_scale, live_extent, error)

    def rotate(term, distance):
        result = REPACK.Term(_roll(term.tags, distance), term.masks, term.switches + 1)
        check(f"rotate {distance:+}", result)
        return result

    def add(left, right):
        result = REPACK.Term(REPACK._union(left.tags, right.tags), left.masks + right.masks,
                             left.switches + right.switches)
        check("raw sum", result)
        return result

    result = None
    for giant in range(max(masks) // ROWS, -1, -1):
        if result is not None:
            result = rotate(result, ROWS)
        for baby in range(ROWS):
            at = masks.get(giant * ROWS + baby)
            if at is None:
                continue
            tags = np.zeros(ORBIT, dtype=np.int64)
            tags[at] = at + 1
            require(np.count_nonzero(tags) == len(at), "aliased Q/K source mask")
            _check(trace, prefix, head, "mask plaintext", 44, transition.modulus, source_scale, weight, E)
            term = REPACK.Term(tags, 1, 0)
            check("source mask product", term)
            for _ in range(baby):
                term = rotate(term, 1)
            result = term if result is None else add(result, term)
    result = rotate(result, -STRIDE)
    if shift:
        result = rotate(result, shift)
    require(np.array_equal(result.tags, expected), "wrong Q/K source-side route")
    result = add(result, rotate(result, HALF))
    # A destination in the second half reads the first half of the NEXT
    # physical replica, including orbit wrap. Keep exact padding tags.
    repeated = np.zeros_like(expected)
    first = np.flatnonzero(expected)
    repeated[first] = expected[first]
    repeated[(first - HALF) % ORBIT] = expected[first]
    require(np.array_equal(result.tags, repeated), "wrong Q/K half-repeat or replica wrap")
    routed = tuple(np.where(repeated, values[(repeated - 1) % PERIOD], 0) for values in clear)
    packed = U._times(routed, U._point(float(weight)))
    oracle = U._repack(pin, rows, prefix, query=query, gain=float(weight))
    require(all(np.array_equal(v, np.tile(ref, ORBIT // PERIOD)) for v, ref in zip(packed, oracle, strict=True)),
            "wrong Q/K clear score ingress or padding")

    gain = transition.gain
    drop = transition.error
    leak = result.masks * E * extent * gain
    switched = result.switches * switch / (transition.prime * transition.scale)
    drift = abs(gain - 1) * live_extent
    _check(trace, prefix, head, "append predivision", 44, transition.modulus, product_scale, live_extent,
           raw_live + (leak + switched + drop) / gain)
    _check(trace, prefix, head, "append Q43", 43, transition.output_modulus, transition.scale, live_extent,
           gain * raw_live + drift + leak + switched + drop)
    scaled_dense = DenseCharges(*(weight * gain * value for value in vars(dense).values()))
    name = LANES[head] if query else "K"
    operand = Operand(name, int(np.count_nonzero(selected)), len(first) * 2, result.masks, result.switches,
                      weighted, source_extent, global_error, scaled_dense, leak, switched, drift,
                      drop, dense_wrap_bits, tuple(trace))
    return operand, repeated, live_extent


def _resident(prefix, cache_tags, appends, live_extent, raw_error, transition):
    trace = []
    head = None  # Both heads borrow the same K state.
    live = max(append.live_error for append in appends)
    leak = sum(append.mask_leak for append in appends)
    switch = sum(append.repack_switch for append in appends)
    deferred = transition.error
    eager = sum(append.drop for append in appends)
    count = int(np.count_nonzero(cache_tags))
    require(count == ORBIT * prefix // (STRIDE // ROWS), "wrong resident K live coverage")
    error = (raw_error + leak + switch) / transition.gain
    _check(trace, prefix, head, "resident deferred Q44", 44, transition.modulus, transition.product, live_extent, error)
    _check(trace, prefix, head, "score-copy predivision", 44, transition.modulus, transition.product, live_extent,
           error + deferred / transition.gain)
    for state, rounding in (("score-copy Q43", deferred), ("resident eager Q43", eager)):
        _check(trace, prefix, head, state, 43, transition.output_modulus, transition.scale, live_extent,
               live + leak + switch + rounding)
    return ResidentKey(count, live, leak, switch, eager, deferred, tuple(trace))


def replay(secret_cap=SECRET_CAP):
    """Build both Q43 ingress bounds for the exact generated three-phase fixture."""
    cap = tail._exact(secret_cap)
    tail.check_source(QKV.base._PROVIDER.read_bytes(), (tail._NATIVE / "README.md").read_text())
    QKV._check_arm(QKV.RAW)
    public, gamma, output = QKV._profiles()
    QKV.parameters.check_profile(public)
    transition, switch = _profile(public)
    source_scale = public.scale(44)
    switches = QKV._switches(QKV.RAW)
    staged, binding, skip = U._generated_composition_operands()
    candidate = U._checked_generated_candidate(staged, binding, skip)
    cosine, sine = U.default_rotary_coefficients(np.asarray(U.POSITIONS), U.FEATURES, U.THETA)
    cosine, sine = cosine[0, 0].astype(float), sine[0, 0].astype(float)
    finite_phases = joint.finite.replay()
    gamma_words, projections = staged[1:3]
    value_weights, value_bias = projections[2]
    value_mass = max(h for h, _ in joint._l1_norms(value_weights, gamma_words))
    roots, mates = tail.root_exponents()
    for rotation in (1, ROWS, -STRIDE, HALF):
        require(np.array_equal(_roll(roots, rotation), roots * pow(5, rotation % ORBIT, 2 * N) % (2 * N)),
                "wrong Q/K physical rotation sign or key index")
    supports = {name: {} for name in LANES}
    slots = np.arange(ORBIT)
    cache_tags = np.zeros(ORBIT, dtype=np.int64)
    appends, phases = [], []
    live_extent = raw_error = F(0)
    gain = gamma.gain * output.gain
    for index, (shape, wires, finite) in enumerate(zip(joint.SHAPES, candidate.phases, finite_phases, strict=True)):
        rows, prefix = shape
        source, plan, table = _phase_wires(index, shape, wires)
        events = joint.drops.replay(shape)
        require(events.shape == shape and len(events.sensitivities) == joint.SITES
                == len({item.event.identity for item in events.sensitivities}),
                "wrong Q/K RMS drop inventory")
        joint._check_finite_phase(finite, shape, events, plan, value_mass, public)
        derivative = max(events.row_bound[:rows])
        require(0 <= derivative <= joint.DERIVATIVE, "wrong Q/K RMS derivative bound")
        active = slice(prefix - rows, prefix)
        qw, qb = QKV.folded_projection(*projections[0], cosine[active], sine[active])
        kw, kb = QKV.folded_projection(*projections[1], cosine[active], sine[active])
        box = QKV._normalized(source, plan, gamma_words, rows)
        diags, bias = QKV._read_table(table, rows)
        pins = U._qkv(table, box, rows)
        operands = []
        key_tags = key_extent = None
        for tile, weights, biases, heads in (
            (0, tuple(np.split(qw, 2, axis=1)), tuple(np.split(qb, 2, axis=1)), (0, 1)),
            (1, (kw, np.broadcast_to(value_weights, (rows, *value_weights.shape))),
             (kb, np.broadcast_to(value_bias, (rows, *value_bias.shape))), (None,)),
        ):
            clear, pre_bias = _tile(rows, box, diags[tile], bias[tile], weights, biases, pins[2 * tile:2 * tile + 2])
            terms, global_error = _raw_charges(box, diags[tile], pre_bias, gamma, output, switches)
            dense_wrap = QKV._local_wrap(QKV.RAW, box, clear, diags[tile], joint.POST_GAMMA)
            for lane, head in enumerate(heads):
                masks, expected, selected = _route_inputs(rows, prefix, head, slots)
                _record_supports(slots[selected], roots, mates, supports["K" if tile else LANES[lane]])
                dense, weighted = _selected_charges(terms, selected, weights[lane], gamma_words,
                                                    finite, derivative, gain, cap)
                operand, tags, extent = _repack(rows, prefix, head, masks, expected, selected, clear,
                                                pins[2 * tile + lane], dense, weighted, global_error, dense_wrap,
                                                source_scale, transition, switch)
                operands.append(operand)
                if head is None:
                    key_tags, key_extent = tags, extent
        # Include the independently audited matched V term in the same secret union.
        value_slots = slots[(slots % PERIOD < HALF) & (slots % STRIDE >= ROWS)
                            & (slots % STRIDE < ROWS + rows)]
        _record_supports(value_slots, roots, mates, supports["V"])
        cache_tags = REPACK._union(cache_tags, np.where(key_tags, key_tags + index * ORBIT, 0))
        expected_live = (slots // ROWS + slots % ROWS) % (STRIDE // ROWS) < prefix
        require(np.array_equal(cache_tags != 0, expected_live), "wrong resident K score layout")
        appends.append(operands[2])
        live_extent = max(live_extent, key_extent)
        raw_error = max(raw_error, operands[2].dense.total)
        key = _resident(prefix, cache_tags, appends, live_extent, raw_error, transition)
        rms_wrap = min(check.headroom for check in finite.trace)
        phases.append(Phase(rows, prefix, tuple(operands[:2]), operands[2], key, rms_wrap))
    return Replay(cap, tuple(phases), _support_audit(supports, cap))


def _check_integrated_fixture():
    # The Q/K and V producers check the full generated candidate, and the
    # sweep binds its captured per-head inputs/programs/cuts to that owner.
    require(U is WRAP.U is joint.U is REPACK.U
            and U._CLEAR_PLAN == WRAP.base.prior.CLEAR_WIRE
            and U.TWO_DECODE_SHAPES == joint.SHAPES == REPACK.SHAPES
            and (CAP, E) == (joint.C0, joint.FRESH_RADIUS)
            and WRAP.PREFIX_INPUTS == ((0, U.SCORE_TOWERS), (1, U.SCORE_TOWERS))
            and WRAP.INPUTS[-1] == (2, 24) and QKV.V_GATE == REPACK.PILOT,
            "Q/K/V generated fixture or ingress assumptions differ")


def _integrated_headroom(sweep):
    expected_heads = tuple((prefix, head) for _, prefix in joint.SHAPES for head in (0, 1))
    expected_rows = tuple((prefix, row) for rows, prefix in joint.SHAPES for row in range(rows))
    require(tuple((head.prefix, head.head) for head in sweep.heads) == expected_heads
            and tuple((row.prefix, row.row) for row in sweep.rows) == expected_rows
            and all(type(row.bound) is F and row.bound >= 0 for row in sweep.rows),
            "Q/K/V integrated head or row coverage differs")
    require(sweep.delayed_score is True, "Q/K/V integrated requires delayed score")
    public = WRAP.parameters.public_profile()
    checks = []
    for head, (source, suffix) in zip(sweep.heads, WRAP._clear_replay(), strict=True):
        require(len(head.cuts) == len(WRAP.INPUTS) and head.cuts[2] == sweep.value_radius
                and all(type(radius) is F and radius >= 0 for radius in head.cuts),
                "Q/K/V integrated cut coverage differs")
        *_, expected = WRAP._prefix_schedule(source, public, True)
        WRAP._prefix_coverage(expected, head.prefix_trace)
        WRAP._coverage(WRAP._suffix_schedule(suffix, q28=True, delayed_score=True), head.suffix_trace)
        checks.extend(check.headroom for check in (*head.prefix_trace, *head.suffix_trace)
                      if check.headroom is not None)
    require(checks and all(type(bits) is int and bits >= 0 for bits in checks),
            "Q/K/V integrated centered wrap failed")
    return min(checks)


def integrated(secret_cap=SECRET_CAP):
    """Compose fresh Q/K and joint V bounds at one matched-secret cap.

    The conditional verdict includes upstream gates, all six final rows,
    strict centered wrap, and the matched term only. The generic sweep's
    prefix C500, cubic, routed C1807 and downstream profiles are inherited.
    """
    cap = tail._exact(secret_cap)
    _check_integrated_fixture()
    qk = replay(cap)
    value = joint.compare(cap)
    require(qk.secret_cap == value.secret_cap == cap
            and tuple((phase.rows, phase.prefix) for phase in qk.phases) == joint.SHAPES
            and len(value.selected) == len(value.resident) == len(joint.SHAPES),
            "Q/K/V phase or matched cap differs")
    selected = value.selected_radius
    # Recover the V wrap trace from its owner: compare() returns the resident
    # values but not the strict source, mask, drop and append checks.
    _, v_phases = REPACK.replay(selected, global_radius=value.global_kv)
    require(tuple(phase.prefix for phase in v_phases) == tuple(prefix for _, prefix in joint.SHAPES)
            and tuple(phase.charges.total for phase in v_phases) == value.resident
            and all(phase.trace and (phase.trace[-1].state, phase.trace[-1].towers)
                    == ("resident cache / SSA2", WRAP.INPUTS[-1][1]) for phase in v_phases),
            "Q/K/V resident V replay differs")
    v_checks = [check.headroom for phase in v_phases for check in phase.trace]
    require(all(type(bits) is int and bits >= 0 for bits in v_checks), "Q/K/V resident V centered wrap failed")
    query, key, resident = qk.query_radius, qk.eager_key_radius, max(value.resident)
    sweep = WRAP.integrated_sweep(delayed_score=True, centered_cap=CAP,
                                  query_radius=query, key_radius=key, value_radius=resident)
    require(sweep.delayed_score is True and (sweep.centered_cap, sweep.query_radius, sweep.key_radius,
                                            sweep.value_radius) == (CAP, query, key, resident),
            "Q/K/V integrated sweep consumed different ingress")
    headroom = min(qk.min_wrap_bits, min(v_checks), _integrated_headroom(sweep))
    return Integrated(qk, selected, value.resident, sweep, headroom)


def main():
    composition = integrated()
    result = composition.qk
    print("Generated Q54 Q/K CPU replay; conditional remainder, encoding and key-switch bounds.")
    print(f"Caps: Q {QUERY_GATE}, K {KEY_GATE}; qualify eager resident Q43 with separate ingress radii.")
    for phase in result.phases:
        bounds = (*(q.radius for q in phase.queries), phase.key.eager_radius, phase.key.deferred_radius)
        print(f"prefix {phase.prefix}: Q0/Q1/K eager/K deferred "
              f"{tuple(ceil(v * 10**12) for v in bounds)} × 1e-12")
    print(f"Eager {'PASS' if result.eager_passes else 'NOT CERTIFIED'}; "
          f"minimum all-root wrap {result.min_wrap_bits} bits.")
    eager_common = max(result.query_radius, result.eager_key_radius) <= COMMON_GATE
    deferred_common = max(result.query_radius, result.deferred_key_radius) <= COMMON_GATE
    print(f"Common {COMMON_GATE} gate: eager {'PASS' if eager_common else 'NOT CERTIFIED'}, "
          f"deferred {'PASS' if deferred_common else 'NOT CERTIFIED'}.")
    support = result.supports
    print(f"IID ternary matched-secret term: {support.distinct_union} supports of {support.roots_per_support}; "
          f"union failure exponent >= {int(1000 * support.failure_bits_lower) / 1000} bits per distinct secret.")
    sweep = composition.sweep
    radii = (sweep.query_radius, sweep.key_radius, sweep.value_radius, composition.selected_v_radius)
    print(f"Q/eager K/resident V/selected V {tuple(ceil(v * 10**12) for v in radii)} × 1e-12.")
    prefix_checks = sum(len(head.prefix_trace) for head in sweep.heads)
    suffix_checks = sum(len(head.suffix_trace) for head in sweep.heads)
    print(f"Attention wrap checks: {prefix_checks} prefix, {suffix_checks} Q28 delayed reciprocal suffix.")
    for row in sweep.rows:
        print(f"prefix {row.prefix} row {row.row}: bound <= {ceil(row.bound * 10**12)} × 1e-12.")
    worst = composition.worst_row
    print(f"Integrated {'PASS' if composition.passes else 'NOT CERTIFIED'} under stated hypotheses; "
          f"worst prefix {worst.prefix} row {worst.row}, minimum wrap {composition.min_wrap_bits} bits.")


if __name__ == "__main__":
    main()
