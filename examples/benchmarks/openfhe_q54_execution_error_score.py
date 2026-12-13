"""Conditional Q36 score-cut sensitivity on the generated delayed-value graph.

The baseline uses ideal score products/adds; --cubic-charges adds the pinned
SSA62–68 arithmetic charges. --prefix-radii replaces the scalar SSA54
assumption with a directed physical-orbit prefix comparison. No encrypted
execution is sampled.
"""

from argparse import ArgumentParser
from dataclasses import dataclass, fields
from fractions import Fraction as F
from functools import cache, lru_cache
from hashlib import sha256
from math import ceil, prod
from struct import pack, unpack_from

import numpy as np

from benchmarks.research.rosetta_public_encoder import mul_word
from examples.benchmarks import openfhe_q54_execution_error_prefix as prefix
from examples.benchmarks import openfhe_q54_execution_error_window as window


base, routed, residual = window.base, window.routed, window.residual
Q, U = window.Q, window.U
_add, _mul, _fixed, _mag, _positive_mul = window._add, window._mul, window._fixed, window._mag, window._positive_mul
E54, E68 = F(5, 10**6), F(1, 10**5)
CENTERED_CAP = 1807
KEY_COEFFICIENT_CAP = 39
TOWERS = 36
_DIGITS = (27, 9)
_AUTOMORPHISM = 625
_CONSTANTS = (1.0, 1.0, -0.34261572683415065, 0.6573842731658494)
_C = F(_CONSTANTS[2]) + F(_CONSTANTS[3])
_ADD_WORDS = (4398116429269, 4398116429269, -1506863023333, 2891250972357)
_ALIGN_WORD = 4398116429269
_GRAPH = (
    (5, 54, 4), (0, 54, 55), (5, 56, 4), (5, 57, 4), (0, 56, 58), (5, 59, 16), (0, 59, 60),
    (4, 61, 0), (2, 62, 0), (2, 63, 0), (1, 63, 63), (2, 65, 0), (2, 66, 0), (1, 64, 67),
)
_PHYSICAL = (
    (55, 0, (0, 8, 16, 24)), (57, 0, (4, 20)), (58, 0, (0, 16)),
    (60, 0, (12,)), (60, 1, (8,)), (60, 2, (4,)), (60, 3, (0,)),
)


def _check_graph(records, levels, order):
    def op(ssa):
        return unpack_from("<HHH", records[ssa - 3])

    base.prior.require(order == U._DELAYED_VALUE_ORDER and 54 in order, "score execution order differs")
    start = order.index(54)
    base.prior.require(order[start:start + 22] == tuple(range(54, 76)),
                       "score execution order differs")
    base.prior.require(op(54) == (6, 53, 0) and tuple(map(op, range(55, 69))) == _GRAPH
                       and tuple(levels[54:69]) == (36,) * 11 + (35,) * 3 + (34,),
                       "score graph or levels differ")
    base.prior.require(tuple(records[ssa - 3][6:] for ssa in (63, 64, 66, 67))
                       == tuple(pack("<d", c) for c in _CONSTANTS),
                       "score wire constants differ")
    # Track the incoming SSA54 copies as well as each new physical error.
    values = {54: {(54, 0): (0,)}}
    for ssa, (code, left, right) in enumerate(_GRAPH[:7], 55):
        terms = values[left].copy()
        if code == 5:
            steps = U.ROTATION_CHAINS.get(right, (right,))
            base.prior.require(steps == (4,) * (right // 4), "score physical rotation sign or count differs")
            for substep, step in enumerate(steps):
                terms = {site: tuple(h + step for h in offsets) for site, offsets in terms.items()}
                terms[ssa, substep] = (0,)
        else:
            for site, offsets in values[right].items():
                terms[site] = terms.get(site, ()) + offsets
        values[ssa] = terms
    routes = values[61]
    actual = tuple((ssa, substep, tuple(sorted(offsets))) for (ssa, substep), offsets in sorted(routes.items())
                   if ssa != 54)
    base.prior.require(routes[54, 0] == window.ROUTES and actual == _PHYSICAL
                       and base.Switch("Attention/score", 55, 0, 4, TOWERS, 1, (0,)).key_index == _AUTOMORPHISM,
                       "score physical switch uses differ")


def _capture(local):
    _check_graph(local["records"], local["levels"], local["execution_order"])
    captured = tuple(np.asarray(local["values"][ssa], dtype="<f8", order="C").tobytes()
                     for ssa in (54, 61, 63, 68))
    for data in captured:
        base.prior.require(all(np.array_equal(*np.split(endpoint, 2))
                               for endpoint in residual._endpoints(data, base.prior.SLOTS)),
                           "score clear feature replicas differ")
    return captured


def _digit_bound(public, towers=TOWERS):
    window._checked_public(public)
    base.prior.require(type(towers) is int and towers in (35, 36), "expected Q35 or Q36 HYBRID basis")
    q = tuple(modulus for modulus, _ in public.q[:towers])
    p = tuple(modulus for modulus, _ in public.p)
    digits = q[:27], q[27:]
    base.prior.require(tuple(map(len, digits)) == (27, towers - 27) and p == routed.lift.P_BASIS
                       and base.S == 4096, "score HYBRID digits, P basis or secret cap differ")
    return F(KEY_COEFFICIENT_CAP * base.N**2 * sum(len(digit) * prod(digit) for digit in digits), prod(p))


def _route_switches(point, roots, period):
    orbit = len(roots)
    base.prior.require(orbit == base.N // 2 and len(point) == orbit and period == base.prior.SLOTS
                       and orbit == 16 * period and all(type(radius) is int and radius >= 0 for radius in point),
                       "score full physical replica coverage differs")
    # Positive rotation reads source j+4. Check the full orbit including wrap;
    # the negative exponents follow by negation and give the same magnitude
    # bounds (real polynomials and symmetric unsigned-lift bias).
    base.prior.require(roots[0] == 0 and set(roots) == set(range(0, base.N, 2))
                       and all((2 * roots[(j + 1) % orbit] + 1) == (2 * root + 1) * 5 % (2 * base.N)
                               for j, root in enumerate(roots)),
                       "score physical automorphism direction or root coverage differs")
    offsets = tuple(h for _, _, offsets in _PHYSICAL for h in offsets)
    return tuple(sum(point[(j + h) % orbit] for h in offsets) for j in range(orbit))


def _fold(point, roots, period):
    physical = _route_switches(point, roots, period)
    folded = [max(physical[j::period]) for j in range(period)]
    return tuple(folded)


@cache
def _physical_switch_radii():
    public = window.parameters.public_profile()
    root_radii = routed._point_radii(CENTERED_CAP * Q, CENTERED_CAP * Q, _digit_bound(public), public.scale(TOWERS))
    return _route_switches(root_radii, residual._slot_roots(base.N), base.prior.SLOTS)


@cache
def _switch_radii():
    physical = _physical_switch_radii()
    period = base.prior.SLOTS
    return tuple(max(physical[j::period]) for j in range(period))


@dataclass(frozen=True)
class ScoreSlot:
    e68: int
    squared54: int  # Without 8*c73.
    squared68: int
    coupled75: int
    separate75: int  # Same SSA68 propagation, with no shared-source cancellation.
    independent75: int  # Old SSA68 cut assumption, independent of SSA54.
    witness68: int
    cubic_charge: int = 0


@dataclass(frozen=True)
class CubicCharges:
    add_one: int
    add_pair: int
    align_drift: tuple[int, int]
    square_drift: tuple[int, int]
    product_drift: tuple[int, int]
    align_round: int
    square_noise: int
    product_noise: int


def _cubic_parameters(public, mode):
    window._checked_public(public)
    base.prior.require((type(mode) is str and mode == "generic") or (type(mode) is int and mode == 500),
                       "expected generic or centered C500 cubic drops")
    a36, a35, a34 = (public.scale(n) for n in (36, 35, 34))
    # NATIVEINT=64 FLEXIBLEAUTO degree-one AddScalar: the CryptoContext
    # dispatches negative additions as subtraction of the positive lift.
    words = tuple((1 if c > 0 else -1) * mul_word(abs(F(c)), scale)
                  for c, scale in zip(_CONSTANTS, (a36, a36, a35, a35), strict=True))
    align_word = public.scalar(36, 35)
    g = public.alignment_drift(36, 35, align_word)
    u, v = (public.product_drift(n) for n in (36, 35))
    base.prior.require(words == _ADD_WORDS and align_word == _ALIGN_WORD and g > 0 > u and v > 0,
                       "score encoder words or signed gains differ")

    def round_radius(scale):
        sup, norm = window._remainder_split(mode, scale)
        return sup + base._routed_l2((0,)) * norm

    def relin_radius(towers, scale):
        # One degree-two relin before each drop; divide at the dropped prime
        # times the canonical output scale, not the pre-drop scale squared.
        return (20 * base.N * (1 + base.S) + _digit_bound(public, towers)) / (public.q[towers - 1][0] * scale)

    return CubicCharges(
        _fixed(abs(words[0] / a36 - 1))[1], _fixed(abs(sum(words[2:]) / a35 - _C))[1],
        _fixed(g), _fixed(u), _fixed(v), _fixed(round_radius(a35))[1],
        _fixed(relin_radius(36, a35) + round_radius(a35))[1],
        _fixed(relin_radius(35, a34) + round_radius(a34))[1],
    )


def _cubic_radius(x_cap, charges):
    # X bounds the perturbed coordinate x-v. A and B bound the *ideal*
    # factors at that coordinate. The scalar adds execute before alignment
    # of A, and the two opposite-sign adds to B execute after the first drop.
    x_squared = _positive_mul(x_cap, x_cap)
    a_cap, b_cap = x_cap + Q, x_squared + _fixed(abs(_C))[1]
    d = charges.add_one
    a = (_positive_mul(Q + charges.align_drift[1], 2 * d)
         + _positive_mul(_mag(charges.align_drift), a_cap) + charges.align_round)
    b = (_positive_mul(Q + charges.square_drift[1], _positive_mul(2 * x_cap + d, d))
         + _positive_mul(_mag(charges.square_drift), x_squared) + charges.square_noise + charges.add_pair)
    mixed = _positive_mul(a, b_cap) + _positive_mul(b, a_cap) + _positive_mul(a, b)
    return (_positive_mul(Q + charges.product_drift[1], mixed)
            + _positive_mul(_mag(charges.product_drift), _positive_mul(a_cap, b_cap)) + charges.product_noise)


def _slot(z, x, y, k, own, shifted, independent, witness, charges=None):
    """Propagate complex disks: u = e54[j], v = u + other routes + switches."""
    t = own + shifted
    xx = _mul(x, x)
    derivative = _add(_add(_mul((3 * Q, 3 * Q), xx), _add(x, x)), _fixed(_C))
    p1 = -derivative[1], -derivative[0]
    p2 = _add(_mul((3 * Q, 3 * Q), x), (Q, Q))
    h = 0 if charges is None else _cubic_radius(_mag(x) + t, charges)
    # H is an independent additive error at SSA68. It belongs in both the
    # squared perturbation and the remainder of y², never in the signed p1.
    rp = window._polynomial_remainder((_mag(p2), Q), t) + h
    delta68 = _positive_mul(_mag(p1), t) + rp

    aa, bb = _mul(z, z), _mul(y, y)
    la, lb = _add(z, z), _mul(_add(y, y), p1)
    ra = _positive_mul(own, own)
    rb = _positive_mul(2 * _mag(y), rp) + _positive_mul(delta68, delta68)
    da = _positive_mul(_mag(la), own) + ra
    db = _positive_mul(_mag(lb), t) + rb
    a, b = _mul(_mul(k, bb), la), _mul(_mul(k, aa), lb)
    remainder = _positive_mul(_mag(k), _positive_mul(_mag(bb), ra) + _positive_mul(_mag(aa), rb)
                              + _positive_mul(da, db))
    coupled = _positive_mul(_mag(_add(a, b)), own) + _positive_mul(_mag(b), shifted) + remainder
    separate = _positive_mul(_mag(a), own) + _positive_mul(_mag(b), t) + remainder
    old_db = _positive_mul(2 * _mag(y) + independent, independent)
    old = _positive_mul(_mag(k), _positive_mul(_mag(bb), da) + _positive_mul(_mag(aa), old_db)
                        + _positive_mul(da, old_db))
    # Explicit real witness: constant SSA54 perturbation across all slots,
    # hence e61 = 8*e54 with switches off. Distance of signed change from zero.
    w2 = _mul(witness, witness)
    lo, hi = _add(_mul(p1, witness), _mul(w2, _add(p2, (-witness[1], -witness[0]))))
    return ScoreSlot(delta68, da, db, min(coupled, separate), separate, old, max(lo, -hi, 0), h)


@lru_cache(maxsize=12, typed=True)
def _slot_bounds(clear, switches, charges=None):
    base.prior.require(type(switches) is bool, "expected exact score switch mode")
    base.prior.require(charges is None or (type(charges) is CubicCharges and switches),
                       "cubic charges require the routed Q36 switch arm")
    source, _, coordinate, cubic = map(window._clear_fixed, clear.score)
    size = len(source)
    routes = _switch_radii() if switches else (0,) * size
    own, independent = (_fixed(radius)[1] for radius in (E54, E68))
    witness = (0, 0) if switches else _fixed(8 * E54)
    k = _fixed(8 * clear.coefficients[0])
    return tuple(_slot(z, x, y, k, own, 7 * own + bias, independent, witness, charges)
                 for z, x, y, bias in zip(source, coordinate, cubic, routes, strict=True))


def _summary(clear, slots):
    active = np.tile(U._layout(clear.phase.active_rows, clear.phase.prefix)[1].ravel(),
                     base.prior.SLOTS // base.prior.STRIDE)
    fields = ("e68", "witness68", "coupled75", "separate75", "independent75")
    return tuple(tuple(max(getattr(slot, field) for slot, enabled in zip(slots, active, strict=True)
                           if enabled == bucket) for field in fields) for bucket in (True, False))


@cache
def _charged_suffix():
    replay = base._trusted_replay(base.generated_replay())
    public = window.parameters.public_profile()
    clear = window._clear_heads()
    cap = CENTERED_CAP * Q
    point = routed._point_radii(cap, cap, routed._digit_cap(public), public.scale(32))
    downstream = []
    for i, (generated, (head, switches)) in enumerate(zip(clear, routed._heads(replay), strict=True)):
        budget = window._coupled_head(generated, i, public=public)["joint"]
        radii = routed._fold_radii((point,) * len(switches), switches, routed.PERIOD)
        downstream.append((generated, head, budget, radii))
    return replay, public, tuple(downstream)


def _project_charged(suffix, score_slots, *, v_radius=F(1, 10**5)):
    replay, public, downstream = suffix
    q29_switch = window._q29_switch_l2(public, (27, 2))
    noise = window.EarlyNoise(F(0), F(0), 500, None)
    heads = []
    for (generated, head, budget, radii), slots75 in zip(downstream, score_slots, strict=True):
        caps, early, slots = window._early_alignment_window(
            generated, public, (500, 500), noise=noise, routed82=radii, score_slots=slots75)
        heads.append(window._sensitivity_head(generated, head, budget, caps, (500, 500, 500),
                                              public=public, q29_switch=q29_switch, early=early, slots=slots))
    return window._sensitivity_rows(replay, heads, v_radius)


def _charged_rows(clear):
    base.prior.require(clear is window._clear_heads(), "cubic charges require the generated clear heads")
    suffix = _charged_suffix()
    for mode in ("generic", 500):
        charges = _cubic_parameters(suffix[1], mode)
        slots = tuple(_slot_bounds(head, True, charges) for head in clear)
        h_max = max(s.cubic_charge for head in slots for s in head)
        score_max = max(s.coupled75 for head in slots for s in head)
        yield mode, h_max, score_max, _project_charged(suffix, slots)


def _bound_prefix_radii(clear, expected, row):
    require = base.prior.require
    binding = "SSA54 prefix phase/head or packed digest differs"
    require(type(row) is prefix.HeadRadius and type(row.prefix) is type(row.head) is int
            and type(row.packed_sha256) is str and (row.prefix, row.head) == (expected.prefix, expected.index)
            and (row.prefix, row.head) == (clear.phase.prefix, clear.index)
            and row.packed_sha256 == clear.phase.program == sha256(expected.program).hexdigest(), binding)
    require(expected.endpoints[54] == clear.score[0] and expected.levels[54] == TOWERS,
            "SSA54 prefix clear cut or level differs")
    # The prefix replay validates the pre-cut schedule; bind both sides to
    # the same program and audit the exact continuation and physical routes.
    order = U._DELAYED_VALUE_ORDER
    records = U._audit_packed_wire(expected.program, "SSA54 prefix coupling")
    U._check_delayed_value_order(expected.program, order)
    levels = list(expected.levels)
    for ssa in range(55, 69):
        op, left, right = unpack_from("<HHH", records[ssa - 3])
        level = min(levels[left], levels[right]) if op in (0, 1) else levels[left]
        levels.append(level - (op == 1))
    _check_graph(records, levels, order)
    data = row.radii54
    require(type(data) is bytes and len(data) == 8 * prefix.ORBIT,
            "expected an immutable full physical SSA54 orbit")
    radius = np.frombuffer(data, "<f8")
    require(np.isfinite(radius).all() and np.all(radius >= 0), "invalid physical SSA54 radius")
    active = np.tile(np.frombuffer(expected.active, np.bool_), prefix.ORBIT // prefix.PERIOD)
    require(type(row.active_max) is type(row.padding_max) is float
            and row.active_max == float(radius[active].max()) and row.padding_max == float(radius[~active].max()),
            "SSA54 radius summary differs from physical orbit")
    return tuple(ceil(F(float(value)) * Q) for value in radius)


def _couple_physical(clear, radii, switches, charges):
    period, orbit = base.prior.SLOTS, base.N // 2
    base.prior.require(window._valid_routed_row(radii, orbit) and window._valid_routed_row(switches, orbit),
                       "expected full physical Q50 score radii")
    source, _, coordinate, cubic = map(window._clear_fixed, clear.score)
    k = _fixed(8 * clear.coefficients[0])
    names = tuple(field.name for field in fields(ScoreSlot))
    folded = []
    for j, (z, x, y) in enumerate(zip(source, coordinate, cubic, strict=True)):
        replicas = set()
        for p in range(j, orbit, period):
            shifted = switches[p] + sum(radii[(p + offset) % orbit] for offset in window.ROUTES[1:])
            replicas.add((radii[p], shifted))
        # Each bound is monotone in both radii. Exact duplicates or dominated
        # physical pairs cannot improve any of the componentwise maxima.
        peak = -1
        candidates = []
        for own, shifted in sorted(replicas, reverse=True):
            if shifted > peak:
                candidates.append(_slot(z, x, y, k, own, shifted, 0, (0, 0), charges))
                peak = shifted
        folded.append(ScoreSlot(*(max(getattr(s, name) for s in candidates) for name in names)))
    return tuple(folded)


@dataclass(frozen=True)
class PrefixProjection:
    rows: tuple[F, ...]
    e54_max: F
    e54_padding: F
    e68_max: F
    cubic_max: F
    ssa75_max: F


def _physical_prefix_slots(clear, expected, row, public):
    values = _bound_prefix_radii(clear, expected, row)
    slots = _couple_physical(clear, values, _physical_switch_radii(), _cubic_parameters(public, "generic"))
    return F(max(values), Q), slots


def project_prefix_radii(heads):
    """Compose six conditional SSA54 physical disks in pinned phase/head order.

    Keep generic cubic charges, Q36/Q32 switch C1807, downstream C500 and
    V=1e-5. Radius bytes use the positive powers-of-five orbit starting at
    exponent one, with conjugate-magnitude symmetry. External radii and their
    ordering are assumptions. Use wrap.integrated_sweep to generate and bind
    the disks internally. E54 is only a diagnostic.
    """
    clear = window._clear_heads()
    base.prior.require(type(heads) is tuple and len(heads) == len(clear), "expected six ordered SSA54 radius heads")
    public = window.parameters.public_profile()
    e54, slots = zip(*(_physical_prefix_slots(c, expected, row, public)
                      for c, expected, row in zip(clear, prefix._clear_heads(), heads, strict=True)), strict=True)
    rows = _project_charged(_charged_suffix(), slots)
    return PrefixProjection(rows, max(e54),
                            F(max(ceil(F(h.padding_max) * Q) for h in heads), Q),
                            *(F(max(getattr(s, field) for head in slots for s in head), Q)
                              for field in ("e68", "cubic_charge", "coupled75")))


def _prefix_comparison():
    print("SSA54 prefix composition: generic cubic charges, Q36/Q32 centered B/A <=1807, "
          "downstream C500, V=1e-5; SSA54=5e-6 diagnostic, final row gate=0.001.", flush=True)
    print("Assumptions and omissions:", "; ".join(prefix.OMITTED[:2]), flush=True)
    print("Downstream caps, ownership and arithmetic remain conditional; "
          "no whole-graph no-wrap certificate, native fit or Decode evidence.", flush=True)
    print(f"Q36 routed SSA61 switch peak: {float(F(max(_physical_switch_radii()), Q)):.9g}", flush=True)
    print("Rows ordered by prefix 4, 5, 6, heads 0 then 1. SSA75 diagnostic is the coupled "
          "score increment before the downstream gain/rounding overlay.", flush=True)
    for cap, qr, kr in ((500, F(0), F(0)), (500, F(1, 4_000_000), F(1, 4_000_000)),
                        (200, F(0), F(0)), (100, F(0), F(0))):
        eager, delayed = prefix.compare(centered_cap=cap, query_radius=qr, key_radius=kr)
        for label, heads in (("delayed Q43", delayed), ("eager Q42", eager)):
            if label == "eager Q42" and (cap != 500 or qr):
                continue
            projection = project_prefix_radii(heads)
            fields = (projection.e54_max, projection.e54_padding, projection.e68_max,
                      projection.cubic_max, projection.ssa75_max)
            print(f"  {label} C={cap} Q={qr} K={kr}: e54/padding/e68/cubic/SSA75 "
                  f"{[f'{float(value):.9g}' for value in fields]}, e54 "
                  f"{'within' if projection.e54_max <= E54 else 'exceeds'} diagnostic; "
                  f"rows {list(map(base._ceil_units, projection.rows))} (ceil in 1e-12), "
                  f"{sum(bound <= window.GATE for bound in projection.rows)}/6 within gate.", flush=True)


def _charged_comparison(clear):
    print("Charged comparison keeps routed Q36/Q32 C1807 caps, the downstream C500 profile and V=1e-5. "
          "Generic uses a whole-root norm converted to a per-slot bound; "
          "C500 assumes normalized centered c1 remainder <= 500 at every root of each new drop.")
    for mode, h_max, score_max, rows in _charged_rows(clear):
        print(f"  SSA65/align64/SSA68={mode}: H/SSA75 maxima "
              f"{[base._ceil_units(F(n, Q)) for n in (h_max, score_max)]}; "
              f"rows {list(map(base._ceil_units, rows))} (ceil in 1e-12); "
              f"{sum(row <= window.GATE for row in rows)}/6 within gate")
    print("Charged arms still assume the upstream SSA54 and resident V radii, matching physical scales, "
          "and key/secret and centered caps. No linked execution, cap certification or centered no-wrap evidence.")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--rows", action="store_true", help="also compose the existing slotwise suffix")
    parser.add_argument("--cubic-charges", action="store_true", help="compare generic and centered SSA62–68 charges")
    parser.add_argument("--prefix-radii", action="store_true", help="compose physical SSA54 prefix radii to final rows")
    args = parser.parse_args()
    clear = window._clear_heads()
    if args.prefix_radii:
        _prefix_comparison()
        if not (args.rows or args.cubic_charges):
            return
    print(f"Conditional e54={E54}; old independent e68={E68}; "
          f"Q36 a36={window.parameters.public_profile().scale(36)}, HYBRID {_DIGITS}, S=4096.", flush=True)
    print(f"Seven physical +4 switches / 12 uses; centered B/A <= {CENTERED_CAP}, "
          f"key coefficient <= {KEY_COEFFICIENT_CAP}; SSA61 switch peak (ceil in 1e-12): "
          f"{base._ceil_units(F(max(_switch_radii()), Q))}.")
    print("Per head, active then inactive: SSA68 upper, real-witness lower, coupled SSA75 upper, "
          "separate same-input SSA75 upper, old independent-cut SSA75 upper (units of 1e-12 "
          "rounded outward; witness only in switch-off arm).")
    for switches in (False, True):
        for head in clear:
            bounds = _summary(head, _slot_bounds(head, switches))
            report = [[value * 10**12 // Q if i == 1 else base._ceil_units(F(value, Q))
                       for i, value in enumerate(bucket)] for bucket in bounds]
            print(f"  Q36 switches={switches}, prefix={head.phase.prefix} head={head.index}: {report}")
    print("Baseline local omissions: upstream SSA54 error production; SSA65/68/69/73/74/75 drops, "
          "scalar/plaintext encoding, gains and alignment drift, relin/key noise except the "
          "conditional Q36 switch term. First unaccounted drop: SSA65 (Q36 -> Q35). "
          "Centered tails and key/secret caps are assumptions; no linked execution or no-wrap evidence.")
    if args.rows:
        window._score_sensitivity_rows(clear)
    if args.cubic_charges:
        _charged_comparison(clear)


if __name__ == "__main__":
    main()
