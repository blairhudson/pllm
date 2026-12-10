"""Generated-only reference for a candidate RMS admission rule; never dispatched."""

from math import isqrt

ONE = 1 << 12
HALF = 1 << 49
ENERGY_MAX = HALF - 2


def signed50(value):
    if type(value) is not int or not -HALF <= value < HALF:
        raise ValueError("expected a signed50 integer")
    return value


def checked_tree_energy(row):
    """Clear model of the A50 circuit; return safe denominator and row bit."""
    radius = isqrt(ENERGY_MAX)
    partials = []
    for value in map(signed50, row):
        valid = -radius <= value <= radius
        partials.append(((value if valid else 0) ** 2, valid))
    while len(partials) > 1:
        merged = []
        for left, right in zip(partials[::2], partials[1::2]):
            total = left[0] + right[0]
            assert total < 2 * HALF
            fits = total <= ENERGY_MAX
            valid = left[1] and right[1] and fits
            merged.append((total if valid else 0, valid))
        if len(partials) % 2:
            merged.append(partials[-1])
        partials = merged
    energy, valid = partials[0]
    return energy + 1, valid


def rms_row(row, gamma):
    """Return (normalized row, validity) with whole-row-zero energy fallback."""
    width = len(row)
    if not 1 <= width <= 4096 or len(gamma) != width:
        raise ValueError("invalid RMS geometry")
    row = tuple(map(signed50, row))
    gamma = tuple(map(signed50, gamma))
    denominator = sum(value * value for value in row) + 1
    if denominator >= HALF:
        return (0,) * width, False
    exponent = denominator.bit_length() - 1
    mantissa = (denominator << 7) >> exponent
    inverse = signed50(isqrt(((1 << 55) * width) // (mantissa << exponent)))
    normalized = (signed50(value * inverse) // ONE for value in row)
    return tuple(signed50(value * weight) // ONE
                 for value, weight in zip(normalized, gamma)), True


def two_selection_result(embedding, initial, gamma, select, *, normalize=rms_row):
    """Exercise fixed two-row traversal, feedback, and final masking in clear."""
    tokens = [initial, 0]
    selected = []
    valid = True
    for phase in range(2):
        rows = [normalize(embedding[token], gamma) for token in tokens]
        valid &= all(accepted for _, accepted in rows)
        token = select(rows[phase][0])
        selected.append(token)
        if phase == 0:
            tokens[1] = token
    return tuple(token * valid for token in selected), valid


def release_tokens(masked, valid):
    """Model the receiver's aggregate decision before releasing any token."""
    if not valid:
        return None
    return masked
