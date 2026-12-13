"""Conditional Q36 score-cut sensitivity on the generated delayed-value graph.

The local comparison uses ideal products/adds from SSA54 through SSA75.
Only the switch injections use the pinned Q36 scale. No execution is sampled.
"""

from argparse import ArgumentParser
from dataclasses import dataclass
from fractions import Fraction as F
from functools import cache, lru_cache
from math import prod
from struct import pack, unpack_from

import numpy as np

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


def _digit_bound(public):
    window._checked_public(public)
    q = tuple(modulus for modulus, _ in public.q[:TOWERS])
    p = tuple(modulus for modulus, _ in public.p)
    digits = q[:27], q[27:]
    base.prior.require(tuple(map(len, digits)) == _DIGITS and p == routed.lift.P_BASIS
                       and base.S == 4096, "score HYBRID digits, P basis or secret cap differ")
    return F(KEY_COEFFICIENT_CAP * base.N**2 * sum(len(digit) * prod(digit) for digit in digits), prod(p))


def _fold(point, roots, period):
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
    folded = [0] * period
    for j in range(orbit):
        charge = sum(point[(j + h) % orbit] for _, _, offsets in _PHYSICAL for h in offsets)
        folded[j % period] = max(folded[j % period], charge)
    return tuple(folded)


@cache
def _switch_radii():
    public = window.parameters.public_profile()
    root_radii = routed._point_radii(CENTERED_CAP * Q, CENTERED_CAP * Q, _digit_bound(public), public.scale(TOWERS))
    return _fold(root_radii, residual._slot_roots(base.N), base.prior.SLOTS)


@dataclass(frozen=True)
class ScoreSlot:
    e68: int
    squared54: int  # Without 8*c73.
    squared68: int
    coupled75: int
    separate75: int  # Same SSA68 propagation, with no shared-source cancellation.
    independent75: int  # Old SSA68 cut assumption, independent of SSA54.
    witness68: int


def _slot(z, x, y, k, own, shifted, independent, witness):
    """Propagate complex disks: u = e54[j], v = u + other routes + switches."""
    t = own + shifted
    xx = _mul(x, x)
    derivative = _add(_add(_mul((3 * Q, 3 * Q), xx), _add(x, x)), _fixed(_C))
    p1 = -derivative[1], -derivative[0]
    p2 = _add(_mul((3 * Q, 3 * Q), x), (Q, Q))
    rp = window._polynomial_remainder((_mag(p2), Q), t)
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
    return ScoreSlot(delta68, da, db, min(coupled, separate), separate, old, max(lo, -hi, 0))


@lru_cache(maxsize=12, typed=True)
def _slot_bounds(clear, switches):
    base.prior.require(type(switches) is bool, "expected exact score switch mode")
    source, _, coordinate, cubic = map(window._clear_fixed, clear.score)
    size = len(source)
    routes = _switch_radii() if switches else (0,) * size
    own, independent = (_fixed(radius)[1] for radius in (E54, E68))
    witness = (0, 0) if switches else _fixed(8 * E54)
    k = _fixed(8 * clear.coefficients[0])
    return tuple(_slot(z, x, y, k, own, 7 * own + bias, independent, witness)
                 for z, x, y, bias in zip(source, coordinate, cubic, routes, strict=True))


def _summary(clear, slots):
    active = np.tile(U._layout(clear.phase.active_rows, clear.phase.prefix)[1].ravel(),
                     base.prior.SLOTS // base.prior.STRIDE)
    fields = ("e68", "witness68", "coupled75", "separate75", "independent75")
    return tuple(tuple(max(getattr(slot, field) for slot, enabled in zip(slots, active, strict=True)
                           if enabled == bucket) for field in fields) for bucket in (True, False))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--rows", action="store_true", help="also compose the existing slotwise suffix")
    args = parser.parse_args()
    clear = window._clear_heads()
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
    print("Local omissions: upstream SSA54 error production; SSA65/68/69/73/74/75 drops, "
          "scalar/plaintext encoding, gains and alignment drift, relin/key noise except the "
          "conditional Q36 switch term. First unaccounted drop: SSA65 (Q36 -> Q35). "
          "Centered tails and key/secret caps are assumptions; no linked execution or no-wrap evidence.")
    if args.rows:
        window._score_sensitivity_rows(clear)


if __name__ == "__main__":
    main()
