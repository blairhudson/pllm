"""Private CPU preflight of four coefficient tables for six-row delayed ×4.

Checks ideal encoding range, dense contractions and the terminal skip. The caller
must bind the original serialized tables and the three incoming cut bounds
to the same frozen replay. No generated Mode 8 gate is evaluated or changed.
"""

from fractions import Fraction
from functools import cache
from math import isfinite, prod

import numpy as np

from examples.benchmarks import openfhe_fixed_tail as tail
from examples.benchmarks import openfhe_fixed_upstream as upstream
from examples.benchmarks import openfhe_q54_execution_error_parameters as parameters


_WIDTH = tail.control.WIDTH
_RING = parameters.ORDER // 2
_BABIES = tail.packed.BABIES


@cache
def _silu_wire():
    # Match fixed-tail serialization; an arbitrary record stream must not
    # move the dense table boundary. SiLU arithmetic itself is unpriced.
    control = tail.control
    program = control.PackedSchedule(control.SLOTS, control.RMS_TOWERS - 1, unary=True)
    result = control.packed_silu(program, 0)
    return program.encode(result, output_towers=control.TERMINAL_TOWERS + 2)


def _tables(output_wire, suffix_wire):
    # Read the same little-endian order as read_block_diagonals and
    # read_leveled_tail: head/dense diagonal/slot, and gate/up/2*down.
    if type(output_wire) is not bytes or len(output_wire) != _WIDTH**2 * 8:
        raise ValueError("invalid Q54 O wire extent")
    if type(suffix_wire) is not bytes:
        raise ValueError("invalid Q54 MLP wire extent")
    silu = _silu_wire()
    if len(suffix_wire) - len(silu) != 3 * _WIDTH**2 * 8:
        raise ValueError("invalid Q54 MLP wire extent")
    if not suffix_wire.startswith(silu):
        raise ValueError("invalid Q54 MLP wire prefix")
    output = np.frombuffer(output_wire, "<f8").reshape(2, upstream.FEATURES, _WIDTH)
    dense = np.frombuffer(suffix_wire, "<f8", offset=len(silu)).reshape(3, _WIDTH, _WIDTH)
    tail._coefficient_limit(output, upstream._WIRE_COEFFICIENT_LIMIT, "Q54 O")
    tail._coefficient_limit(dense, upstream._WIRE_COEFFICIENT_LIMIT, "Q54 dense")
    _, up, folded_down = dense
    return (tail._q54_exact_ldexp(output, 2, "O"),
            tail._q54_exact_ldexp(up, 2, "up"), folded_down)


def _skip(wire, rows):
    # consume_generated_q54_fixture reads binary64 slots; the frozen
    # six-row serializer additionally requires structural zero padding.
    if type(wire) is not bytes or len(wire) != tail.control.SLOTS * 8:
        raise ValueError("invalid Q54 skip wire extent")
    slots = np.frombuffer(wire, "<f8")
    tail._packed_rows(slots, rows)
    return tail._q54_exact_ldexp(slots, 2, "skip").reshape(_WIDTH, tail.control.STRIDE)


def _profile():
    # Reuse the digest-checked ordered Q/P and scale words down to Q20.
    # check_continuation_scales applies the same FLEXIBLEAUTO recurrence
    # through Q2 (each square and divide rounded separately to binary64).
    public = parameters.public_profile()
    q = tuple(prime for prime, _ in public.q)
    scales = {21: public.scale(21), 20: public.scale(20)}
    for n in range(20, 2, -1):
        scales[n - 1] = parameters.binary64(parameters.binary64(scales[n]**2) / q[n - 1])
    if any(not 0 < value < 2**43 for value in scales.values()):
        raise ValueError("invalid Q54 coefficient scale schedule")
    return scales, q


def _encoding_range(scale, maximum, label):
    # The normalized inverse odd-root embedding has l1 row norm one,
    # including conjugates and sparse replicas. The exact scaled
    # coefficient is at most D*maximum; +1 covers ideal nearest rounding.
    # This is a sufficient *range* screen, not a native FFT error bound.
    if scale * maximum + 1 >= 2**52:
        raise ValueError(f"Q54 {label} ideal encoding range exhausted")


def _wrap(modulus, degree, bound, label):
    # Inverse embedding needs no N amplification for an all-root sup.
    # Retain provider_probe.cpp's stronger budget: factor N, one reserve
    # bit, scale bounded by 2**43 per degree, then factor two for centering.
    if (2 * _RING * 2 * 2**(43 * degree)) * bound >= modulus:
        raise ValueError(f"Q54 {label} ideal centered headroom exhausted")


def _drop_bound(bounds, encoded_scale, target_scale, divisor):
    # Exact ring scale, not rounded metadata; after the nominal reset,
    # price the gain and coefficientwise ideal nearest rounding. Actual
    # ciphertext rescale (two components and the secret) is out of scope.
    gain = encoded_scale / (divisor * target_scale)
    rounding = Fraction(_RING, 2) / target_scale
    return tuple(gain * value + rounding for value in bounds)


def _dense(table, incoming, n, scales, q, label):
    _wrap(prod(q[:n]), 1, incoming, f"{label} input")
    # accumulate_dense_projection rotates each baby at Qn/degree one.
    # At Qn/degree two it descends through giants, rotates the current
    # sum by +8 features and adds terms in ascending baby order. Align
    # absolute terms in their final coordinates: all earlier products,
    # sums and rotated partials are subsets up to a common permutation.
    # Nonnegative sums bound them all, even if the signed total cancels.
    scale = scales[n]
    mask_rounding = Fraction(_RING, 2) / scale
    l1 = [Fraction(0)] * _WIDTH
    for step, diagonal in enumerate(table):
        if not np.any(diagonal):
            continue
        absolute = np.abs(diagonal)
        _encoding_range(scale, Fraction(float(absolute.max())), label)
        shift = step // _BABIES * _BABIES
        for feature, coefficient in enumerate(np.roll(absolute, -shift)):
            l1[feature] += Fraction(float(coefficient)) + mask_rounding
    raw = tuple(value * incoming for value in l1)
    _wrap(prod(q[:n]), 2, max(raw), f"{label} pre-drop")
    reduced = _drop_bound(raw, scale**2, scales[n - 1], q[n - 1])
    _wrap(prod(q[:n - 1]), 1, max(reduced), f"{label} post-drop")
    return reduced


def _alignment_scalar(source_scale, pre_drop_scale):
    # Same binary64 RealBig and separately rounded divisions as
    # PublicProfile.scalar. mul_word checks native64 rounding with or
    # without contraction. The public profile's own scale extent stays Q54–Q20.
    big = parameters.binary64(pre_drop_scale**2)
    operand = parameters.binary64(parameters.binary64(big / source_scale) / source_scale)
    if not 2**41 < parameters.binary64(operand * source_scale) < 2**43:
        raise ValueError("Q54 alignment scalar outside rounding band")
    return parameters.mul_word(operand, source_scale)


def _terminal_add(residual, down, scales, q):
    # provider evaluate_tail calls EvalAdd(Q2 Down, restored Q20 residual).
    # OpenFHE AdjustLevelsAndDepthInPlace lifts only the second operand
    # at Q20, trims 17 primes to Q3 without dividing, drops q[2] once,
    # resets the scale to a2, then adds. Check in ciphertext units (×4);
    # the clear replay's final /4 does not buy headroom at any stage.
    source = scales[20]
    target = scales[2]
    word = _alignment_scalar(source, scales[3])
    encoded_scale = source * word
    # The lift has metadata a20² even after trim. Express the exact
    # scaled coefficients in those units for the degree-two checks.
    lifted = max(residual) * encoded_scale / source**2
    _wrap(prod(q[:20]), 2, lifted, "Q20 residual lift")
    _wrap(prod(q[:3]), 2, lifted, "Q3 residual trim")
    aligned = _drop_bound(residual, encoded_scale, target, q[2])
    modulus = prod(q[:2])
    _wrap(modulus, 1, max(aligned), "Q2 aligned residual")
    _wrap(modulus, 1, max(a + b for a, b in zip(aligned, down, strict=True)), "Q2 terminal add")


def _cut(value):
    # Bounded representation: only exact, finite binary64 upper endpoints
    # from the caller's outward replay, interpreted as rational numbers.
    if type(value) is not float or not isfinite(value) or value < 0:
        raise ValueError("invalid Q54 absolute cut bound")
    return Fraction(value)


def _check_delayed_fourfold_coefficients(
    output_wire, skip_wires, suffix_wire, *, context_caps, normalized_caps, gated_caps, check_work=None,
):
    """Refuse on failed sufficient checks; return None without private values.

    Pass the original O bytes, the three original packed skips in 4/1/1
    order and the original PRE64 tail's SiLU/dense suffix. Down is already
    folded by the serializer; its history cannot be inferred from bytes.
    Each cap is a finite nonnegative Python float rounded outward. Per
    phase, context_caps holds two all-root sup bounds at the Q21 O inputs;
    normalized_caps and gated_caps hold all-root sup bounds at the Q10 Up
    and Q3 Down inputs, in the ×4 program's units (including padding).

    Priced: O/Up/Down BSGS, independent Q20 skip encoding, both-head
    accumulation, Q20 residual addition, and ideal Q20→Q2 residual
    alignment and terminal add. Unpriced: incoming cut derivation
    (attention, RMS, gate, SiLU, gated product), native FFT, ciphertext
    noise, key switches, actual rescale rounding, error/accuracy, and
    execution or admission.
    """
    phases = upstream.TWO_DECODE_SHAPES
    if (any(type(seq) is not tuple or len(seq) != len(phases)
            for seq in (skip_wires, context_caps, normalized_caps, gated_caps))
            or any(type(pair) is not tuple or len(pair) != 2 for pair in context_caps)):
        raise ValueError("invalid Q54 six-row phase or head coverage")
    output, up, down = _tables(output_wire, suffix_wire)
    scales, q = _profile()
    for i, (rows, _) in enumerate(phases):
        if check_work is not None:
            check_work()
        skip = _skip(skip_wires[i], rows)
        projected = tuple(_dense(table, _cut(cap), 21, scales, q, f"O head {head}")
                          for head, (table, cap) in enumerate(zip(output, context_caps[i], strict=True)))
        combined = tuple(a + b for a, b in zip(*projected, strict=True))
        modulus = prod(q[:20])
        _wrap(modulus, 1, max(combined), "O both heads")
        skip_max = np.abs(skip).max(axis=1)
        _encoding_range(scales[20], Fraction(float(skip_max.max())), "skip")
        skip_rounding = Fraction(_RING, 2) / scales[20]
        residual = tuple(a + Fraction(float(b)) + skip_rounding for a, b in zip(combined, skip_max, strict=True))
        _wrap(modulus, 1, max(residual), "Q20 residual add")
        _dense(up, _cut(normalized_caps[i]), 10, scales, q, "up")
        delta = _dense(down, _cut(gated_caps[i]), 3, scales, q, "folded-down")
        _terminal_add(residual, delta, scales, q)
