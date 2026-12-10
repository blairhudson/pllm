"""Fixed-size, noiseless prime-ring CMUX reference. Toy only."""

from random import Random

from benchmarks.research.lwe_key_switch_rows import Rounding, switch_modulus


DEGREE = 4
MODULUS = 18014398509404161
GRID = 2 * DEGREE
SELECTORS = 2
BASE = 256
DIGITS = ((MODULUS - 1).bit_length() + 7) // 8
KEY_WORDS = 2 * DIGITS * 2 * DEGREE
NOISE_BOUND = 1
# Rounding a grid center to a source integer costs at most GRID/2
# numerator units, plus GRID per unit of generated LWE error.
INPUT_PHASE_RADIUS = GRID // 2 + GRID * NOISE_BOUND
ACCUMULATOR_NOISE_BOUND = (1 + SELECTORS * 2 * DIGITS * DEGREE * (BASE - 1)) * NOISE_BOUND

type Polynomial = tuple[int, ...]
type Ciphertext = tuple[Polynomial, Polynomial]
type Selector = tuple[Ciphertext, ...]


def round_rotation(words: tuple[int, ...], rounding: Rounding) -> tuple[int, ...]:
    """Admit a cell only under the fixed generated input phase-radius contract."""
    if len(words) != SELECTORS + 1:
        raise ValueError("wrong rotation dimension")
    rounded = switch_modulus(words, MODULUS, GRID, rounding)
    period = GRID * MODULUS
    radius = INPUT_PHASE_RADIUS
    for word, index in zip(words, rounded, strict=True):
        displacement = (word * GRID - index * MODULUS + period // 2) % period - period // 2
        radius += abs(displacement)
    if 2 * radius >= MODULUS:
        raise ValueError("uncertified LUT segment margin")
    return rounded


def add_noise(message: Polynomial, random: Random) -> Polynomial:
    return tuple((word + random.randint(-NOISE_BOUND, NOISE_BOUND)) % MODULUS for word in message)


def negacyclic_product(left: Polynomial, right: Polynomial) -> Polynomial:
    result = [0] * DEGREE
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            power = i + j
            if power < DEGREE:
                result[power] += a * b
            else:
                result[power - DEGREE] -= a * b
    return tuple(word % MODULUS for word in result)


def rotate(poly: Polynomial, power: int) -> Polynomial:
    result = [0] * DEGREE
    for i, word in enumerate(poly):
        position = (i + power) % GRID
        result[position % DEGREE] = word if position < DEGREE else -word % MODULUS
    return tuple(result)


def encrypt(mask: Polynomial, secret: Polynomial, message: Polynomial) -> Ciphertext:
    product = negacyclic_product(mask, secret)
    return mask, tuple((a + b) % MODULUS for a, b in zip(product, message, strict=True))


def sample_selector(bit: int, secret: Polynomial, random: Random, *, noisy: bool = False) -> Selector:
    """Rows with gadget phases G^d times (-bit*s, bit), optionally plus toy errors."""
    rows = []
    for component in range(2):
        for digit in range(DIGITS):
            scale = bit * BASE**digit
            if component == 0:
                message = tuple(-word * scale % MODULUS for word in secret)
            else:
                message = (scale,) + (0,) * (DEGREE - 1)
            if noisy:
                message = add_noise(message, random)
            mask = tuple(random.randrange(MODULUS) for _ in secret)
            rows.append(encrypt(mask, secret, message))
    return tuple(rows)


def external_product(delta: Ciphertext, selector: Selector) -> Ciphertext:
    """Exact low radix-256 digits of both canonical components."""
    output = [[0] * DEGREE for _ in range(2)]
    for component, polynomial in enumerate(delta):
        for digit in range(DIGITS):
            place = BASE**digit
            digits = tuple(word // place % BASE for word in polynomial)
            row = selector[component * DIGITS + digit]
            for lane, row_poly in enumerate(row):
                for i, word in enumerate(negacyclic_product(digits, row_poly)):
                    output[lane][i] += word
    return tuple(word % MODULUS for word in output[0]), tuple(word % MODULUS for word in output[1])


def blind_rotate(
    accumulator: Ciphertext, mask: tuple[int, ...], body: int, selectors: tuple[Selector, ...],
) -> Ciphertext:
    for value in (*mask, body):
        if not 0 <= value < GRID:
            raise ValueError("off-grid rotation word")
    if len(mask) != SELECTORS or len(selectors) != SELECTORS:
        raise ValueError("wrong rotation dimension")
    a, b = accumulator
    a, b = rotate(a, -body), rotate(b, -body)
    for step, selector in zip(mask, selectors, strict=True):
        delta_a = tuple((x - y) % MODULUS for x, y in zip(rotate(a, step), a, strict=True))
        delta_b = tuple((x - y) % MODULUS for x, y in zip(rotate(b, step), b, strict=True))
        add_a, add_b = external_product((delta_a, delta_b), selector)
        a = tuple((x + y) % MODULUS for x, y in zip(a, add_a, strict=True))
        b = tuple((x + y) % MODULUS for x, y in zip(b, add_b, strict=True))
    return a, b
