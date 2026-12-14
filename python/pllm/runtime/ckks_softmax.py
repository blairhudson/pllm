"""Fixed public-range encrypted softmax recipes, with no intermediate decryption.

NEXUS Eq. (4) supplies the repeated-squaring exponential. THOR Appendix C supplies
the polynomial and Algorithm 3 supplies square/normalize. Public shift/range,
delta1=1, delta2=2, and unit-factor Goldschmidt iterations are PLLM adaptations.
"""
from __future__ import annotations

from itertools import repeat
from time import perf_counter

from .ckks_reference import sum_rotated

BOUND = 0.125
DEPTH = 14
NEXUS_SHIFTED = "nexus_shifted"
NEXUS_WIDTH = 8
NEXUS_DENOMINATOR = 256
NEXUS_FLOOR = -16.0
THOR_EXP = (
    9.9999e-1, 9.9999e-1, 5.0002e-1, 1.6667e-1, 4.1653e-2, 8.3316e-3,
    1.3920e-3, 1.9871e-4, 2.4471e-5, 2.7286e-6, 2.9466e-7, 2.6438e-8,
    1.4896e-9, 1.2104e-10, 2.0777e-11, 1.3376e-12,
)


def row_sum(a, x, width):
    # Repeated rows occupy all slots. Sequential one-step rotation needs only
    # one evaluation key and never reads a data-dependent address.
    return sum_rotated(a, x, repeat(1, width - 1))


def double_to(a, x, factor):
    for _ in range(factor.bit_length() - 1):
        x = a.add(x, x)
    return x


def reciprocal(a, u, iterations):
    # 1/u ≈ (1+e)(1+e²)..., e=1-u. Residual is e^(2^iterations).
    # Public range analysis places u in (0,2), independent of private values.
    error = a.add_plain(a.negate(u), 1.0)
    result = a.add_plain(error, 1.0)
    for _ in range(1, iterations):
        error = a.multiply(error, error)
        result = a.multiply(result, a.add_plain(error, 1.0))
    return result


def bounded_reciprocal(a, u, iterations, lower, upper, *, fuse_last=False):
    """Return a scaled Chebyshev reciprocal, public scale, and relative error bound.

    The encrypted u is already scaled to [2*lower/(lower+upper),
    2*upper/(lower+upper)]. The quotient uses the Chebyshev doubling
    identity to guarantee |u * result / scale - 1| <= error in clear
    arithmetic, without encrypted divisions.
    """
    residual = a.add_plain(a.negate(u), 1.0)
    amplitude = (upper - lower) / (upper + lower)
    at_zero = 1.0
    result = a.add_plain(residual, at_zero)
    for step in range(1, iterations):
        amplitude = amplitude**2 / 2
        at_zero = at_zero**2 - amplitude
        square = a.multiply(residual, residual)
        if fuse_last and step == iterations - 1:
            # No subsequent step consumes the last residual. Fold its two
            # public offsets before encoding, saving one packed operation.
            term = a.add_plain(square, at_zero - amplitude)
        else:
            residual = a.add_plain(square, -amplitude)
            term = a.add_plain(residual, at_zero)
        result = a.multiply(result, term)
        del square, term
    amplitude = amplitude**2 / 2
    factor = at_zero**2 - amplitude
    return result, factor, amplitude / factor


def normalize(a, x, width, iterations, *, squared_probabilities=False):
    scaled = double_to(a, x, width) if squared_probabilities else a.multiply_plain(x, 1 / width)
    inverse = reciprocal(a, row_sum(a, scaled, width), iterations)
    return a.multiply(scaled, inverse)


def polynomial(a, x, coefficients=THOR_EXP):
    # Balanced powers, not Horner's fifteen dependent ciphertext products.
    powers = {1: x}
    terms = [a.multiply_plain(x, coefficients[1])]
    for k, coefficient in enumerate(coefficients[2:], 2):
        low = k // 2
        powers[k] = a.multiply(powers[low], powers[k - low])
        terms.append(a.multiply_plain(powers[k], coefficient))
    # Retire cached powers before allocating reduction copies and sums; this
    # keeps the complete polynomial within the admitted live-ciphertext bound.
    powers.clear()
    result = terms[0]
    if len(terms) > 1:
        # Packed lowering can place this add at its dependencies without
        # changing the sum tree or the eager evaluator's lifetime.
        result = getattr(a, "first_reduction_add", a.add)(result, terms[1])
    for term in terms[2:]:
        result = a.add(result, term)
    return a.add_plain(result, coefficients[0])


def repeated_square(a, base):
    for _ in range(8):
        base = a.multiply(base, base)
    return base


def evaluate(a, x, method, width):
    if method == NEXUS_SHIFTED:
        # The client folds the public normalization factor into the base.
        # Padded positions enter as -1 and become zero before multiplication.
        weights = repeated_square(a, a.add_plain(x, 1.0))
        return a.multiply(weights, reciprocal(a, row_sum(a, weights, width), 5))
    if method == "repeated_squaring":
        exponential = repeated_square(a, a.add_plain(a.multiply_plain(x, 1 / 256), 1 - BOUND / 256))
        return normalize(a, exponential, width, 3)
    if method == "square_normalize":
        exponential = polynomial(a, a.multiply_plain(x, 0.5))
        probabilities = normalize(a, exponential, width, 2)
        squared = a.multiply(probabilities, probabilities)
        return normalize(a, squared, width, 2, squared_probabilities=True)
    raise ValueError("unknown encrypted softmax recipe")


def exchange_row(client, provider, scores, method):
    """Evaluate one bounded packed row through the existing local CKKS framing."""
    width = len(scores)
    request = client.request(list(scores) * (client.encoder.slot_count() // width))
    started = perf_counter()
    reply = provider.evaluate(request, lambda a, x: evaluate(a, x, method, width))
    evaluation_seconds = perf_counter() - started
    return client.receive(reply, DEPTH)[:width], (len(request), len(reply)), evaluation_seconds


def setup_session(seal, native, directory, *, width, queries, binding):
    from .ckks_reference import setup

    return setup(
        seal, native, directory, depth=DEPTH, rotation_steps=(1,) if width > 1 else (),
        relinearization=True, live_ciphertexts=32, queries=queries, binding=binding, softmax_width=width,
    )
