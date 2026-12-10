"""Fixed-size, noiseless prime-ring CMUX reference. Toy only."""

from random import Random


DEGREE = 4
MODULUS = 18014398509404161
GRID = 2 * DEGREE
SELECTORS = 2
BASE = 256
DIGITS = ((MODULUS - 1).bit_length() + 7) // 8
KEY_WORDS = 2 * DIGITS * 2 * DEGREE

type Polynomial = tuple[int, ...]
type Ciphertext = tuple[Polynomial, Polynomial]
type Selector = tuple[Ciphertext, ...]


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


def sample_selector(bit: int, secret: Polynomial, random: Random) -> Selector:
    """Noiseless rows whose phases are G^d times (-bit*s, bit)."""
    rows = []
    for component in range(2):
        for digit in range(DIGITS):
            scale = bit * BASE**digit
            if component == 0:
                message = tuple(-word * scale % MODULUS for word in secret)
            else:
                message = (scale,) + (0,) * (DEGREE - 1)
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
