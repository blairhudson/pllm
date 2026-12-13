"""Directed generated CKKS input-cut residuals; no ciphertext or live proof.

The floating inverse FFT proposes public integer polynomials only. Directed
evaluation independently bounds those actual polynomials against the clear
intervals, including padding and every sparse replica. No FFT accuracy
assumption enters the bound.
"""

from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from time import perf_counter

import numpy as np

from examples.benchmarks import openfhe_q54_execution_error as base
from examples.benchmarks import openfhe_q54_execution_error_reciprocal as reciprocal
from examples.benchmarks import openfhe_q54_lift_bound as directed


@dataclass(frozen=True)
class Residual:
    lower: F
    upper: F
    upper_slack: F  # Upper minus exact worst distance over the endpoint boxes, at most.


def _power_of_two(value):
    return type(value) is int and value > 0 and value & (value - 1) == 0


@lru_cache(maxsize=3)
def _slot_roots(size):
    # OpenFHE slot j uses exponent 5**j mod 2N; its conjugate uses -5**j.
    # The transform indexes exponent 2*k+1 by k.
    exponent = 1
    roots = []
    for _ in range(size // 2):
        roots.append(exponent // 2)
        exponent = exponent * 5 % (2 * size)
    base.prior.require(exponent == 1 and len(set(roots)) == size // 2 and all(root % 2 == 0 for root in roots),
                       "odd-root slot coverage differs")
    return tuple(roots)


def _endpoints(data, slots):
    base.prior.require(type(data) is bytes and len(data) == 16 * slots,
                       "invalid clear endpoint extent")
    lo, hi = np.frombuffer(data, dtype="<f8").reshape(2, slots)
    base.prior.require(np.isfinite(lo).all() and np.isfinite(hi).all() and (lo <= hi).all(),
                       "invalid directed clear endpoints")
    return lo, hi


@lru_cache(maxsize=3)
def _plan(size, coefficient_cap):
    return directed.transform_plan(size, tower_count=2 * coefficient_cap)


def residual_bounds(coefficients, scale, endpoint_bytes, *, size, slots):
    """Bound max odd-root residual for signed integer coefficients / exact scale.

    Each real target lies in its directed binary64 interval; its imaginary
    target is zero. The lower bound holds for any choices inside the intervals.
    No modulus or claim about how the signed coefficients were obtained is used.
    """
    base.prior.require(_power_of_two(size) and _power_of_two(slots) and 2 * slots <= size
                       and type(coefficients) is tuple and len(coefficients) == size
                       and all(type(word) is int for word in coefficients),
                       "invalid signed polynomial or packing extent")
    scale = base._snapshot_radius(scale, "expected exact positive polynomial scale")
    base.prior.require(scale > 0, "expected exact positive polynomial scale")
    numerator, denominator = scale.numerator, scale.denominator
    lo, hi = _endpoints(endpoint_bytes, slots)
    unit = directed.S
    largest = max(map(abs, coefficients)) * denominator
    coefficient_cap = max(1, -(-largest // numerator))
    order, stages, error = _plan(size, coefficient_cap)
    # Each exact normalized coefficient is rounded down by < one Q50 unit.
    words = [(word * denominator * unit) // numerator for word in coefficients]
    real, imag = directed.transform(words, order, stages)

    def fixed(endpoint, *, upper):
        n, d = float(endpoint).as_integer_ratio()
        return -(-n * unit // d) if upper else n * unit // d

    boxes = tuple((fixed(a, upper=False), fixed(b, upper=True)) for a, b in zip(lo, hi, strict=True))
    lower_square = upper_square = 0
    for j, root in enumerate(_slot_roots(size)):
        # Sparse packing repeats the logical slots, including their zero
        # padding, in each coset. Evaluate both roots; do not assume the
        # directed transform's approximations are exactly conjugate.
        a, b = boxes[j % slots]
        for index in (root, size - 1 - root):
            r, i = real[index], imag[index]
            lower_square = max(lower_square, max(a - r, r - b, 0)**2 + i*i)
            upper_square = max(upper_square, max(abs(a - r), abs(b - r))**2 + i*i)
    lower = directed.magnitude_bounds(lower_square, error)[0]
    upper = directed.magnitude_bounds(upper_square, error)[1]
    # From the exact max to the reported upper: transform error can enter
    # twice, plus one unit for endpoint expansion and one for ceil(sqrt).
    return Residual(F(lower, unit), F(upper, unit), F(2 * error + 2, unit))


_SCALE = 2**48


def _synthetic_polynomial(endpoint_bytes, imaginary_units):
    """Public real-slot proposal plus exactly ±i*imaginary_units/_SCALE."""
    slots = base.prior.SLOTS
    lo, hi = _endpoints(endpoint_bytes, slots)
    small_size = 2 * slots
    evaluations = np.empty(small_size)
    for root, midpoint in zip(_slot_roots(small_size), lo / 2 + hi / 2, strict=True):
        evaluations[root] = evaluations[small_size - 1 - root] = midpoint
    # Eval uses exp(+i*pi*(2k+1)/n). Undo the positive-frequency FFT
    # and the odd-root twist, then embed the sparse subring via X**stride.
    angle = -1j * np.pi / small_size * np.arange(small_size)
    proposal = (np.fft.fft(evaluations) * np.exp(angle) / small_size).real
    size = base.N
    stride = size // small_size
    coefficients = [0] * size
    coefficients[0] = round(float(proposal[0]) * _SCALE)
    for index in range(1, slots):
        coefficient = round(float(proposal[index]) * _SCALE)
        coefficients[index * stride] = coefficient
        coefficients[(small_size - index) * stride] = -coefficient
    # Antisymmetric pairs evaluate to real numbers, and X**(N/2)
    # evaluates to +i on the generator orbit and -i on its conjugates.
    coefficients[size // 2] = imaginary_units
    return tuple(coefficients)


def generated_residual_rows(replay, *, imaginary_units, centered_cap=500):
    """Return the 15 identified synthetic bounds and their conditional rows."""
    replay = base._trusted_replay(replay)
    alignment_sup = reciprocal._centered_alignment_sup(centered_cap)
    base.prior.require(type(imaginary_units) is int and 0 <= imaginary_units <= _SCALE,
                       "invalid synthetic imaginary offset")
    sites = base.source_cut_sites(replay)
    base.prior.require(len(sites) == 15, "generated source cut coverage differs")
    computed = []
    for cut, data in zip(sites, replay.source_endpoints, strict=True):
        base.prior.require(sha256(data).hexdigest() == cut.digest, "generated endpoint binding differs")
        words = _synthetic_polynomial(data, imaginary_units)
        computed.append((cut, residual_bounds(words, _SCALE, data, size=base.N, slots=base.prior.SLOTS)))
    radii = base._bind_input_radii(replay, ((cut, bound.upper) for cut, bound in computed))
    return tuple(computed), reciprocal._rows(replay, radii, True, 0, alignment_sup)


def main():
    replay = base.generated_replay()
    print(f"Synthetic generated coefficients; {base.N} odd roots per input; live refusal.")
    for units in (2**28, 2**29):
        start = perf_counter()
        bounds, rows = generated_residual_rows(replay, imaginary_units=units)
        print(f"offset={units}/{_SCALE}; cuts={len(bounds)}; elapsed={perf_counter() - start:.2f}s")
        print("Max residual upper / upper arithmetic slack (ceil in 1e-12):",
              base._ceil_units(max(bound.upper for _, bound in bounds)),
              base._ceil_units(max(bound.upper_slack for _, bound in bounds)))
        print("Row bounds (ceil in 1e-12):", list(map(base._ceil_units, rows)))
        print("Conditional row bounds fit" if max(rows) <= base.upstream.UPSTREAM_L2
              else "Conditional row bounds exceed target")
    print("Live refusal: no verified decrypted coefficients, scale or execution binding; C=500 is assumed.")


if __name__ == "__main__":
    main()
