"""Generated-only reference for a candidate RMS admission rule; never dispatched."""

from math import isqrt

ONE = 1 << 12
HALF = 1 << 49


def signed50(value):
    if type(value) is not int or not -HALF <= value < HALF:
        raise ValueError("expected a signed50 integer")
    return value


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


def two_selection_result(embedding, initial, gamma, select):
    """Exercise fixed two-row traversal, feedback, and final masking in clear."""
    tokens = [initial, 0]
    selected = []
    valid = True
    for phase in range(2):
        rows = [rms_row(embedding[token], gamma) for token in tokens]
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
