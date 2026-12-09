"""Reproduce the sealed Maverick attention fixture and O-projection range witness.

Run with ``python -m benchmarks.research.maverick_rotary_fixture_oracle``.
This uses exact rational arithmetic and certified scalar rounding from the
decoder oracle. It reads no checkpoint and calls no host libm or native kernel.
"""

from fractions import Fraction
from hashlib import sha256
from struct import pack
from types import SimpleNamespace

from benchmarks.research import decoder_numeric_reference as decoder
from benchmarks.research import maverick_numeric_encoding_oracle as encoding


WIDTH = 128
SIDE = 256
THETA = 10_000
TOKENS = (1, 2, 4, 5, 7, 8, 10, 11)
GAMMA = (0x3F80, 0x4000, 0x4080, 0x4100, 0x3F00, 0x3E80)
WEIGHTS = (0x01, 0x03, 0x38, 0xB0, 0xBC, 0x34)
SCALES = (0x3F80, 0x4000, 0x4080, 0x4100)


def digest(words):
    """SHA-256 of ordered little-endian BF16 words."""
    return sha256(b"".join(pack("<H", word) for word in words)).hexdigest()


def coefficient_words(table):
    return (word for pair in table for row in pair for word in row[: WIDTH // 2])


def fixture_matrix():
    blocks = tuple(
        tuple(encoding.projection_q8(word, scale) for word in WEIGHTS) for scale in SCALES
    )
    return [
        [
            blocks[2 * (row // WIDTH) + col // WIDTH][
                ((row * 37 + col * 11) ^ (row // 3 + col // 5)) % len(WEIGHTS)
            ]
            for col in range(SIDE)
        ]
        for row in range(SIDE)
    ]


def fixture_outputs(table, tokens=TOKENS):
    matrix = fixture_matrix()
    gamma = tuple(GAMMA[i % len(GAMMA)] for i in range(SIDE))
    query = [[], []]
    key, value = [], []
    for position, token in enumerate(tokens):
        embedding = tuple(
            GAMMA[(token * SIDE + col) % len(GAMMA)]
            ^ (0x8000 if token >= 3 and col == token else 0)
            for col in range(SIDE)
        )
        activation = [
            encoding.q8_i64(encoding.decode_bf16(word).value)
            for word in decoder.norm(embedding, gamma)
        ]
        dots = [sum(a * b for a, b in zip(row, activation)) for row in matrix]
        projected = [encoding.round_bf16_bits(Fraction(dot, 65536)) for dot in dots]
        for head, rows in enumerate(query):
            base = head * WIDTH
            normalized = decoder.norm(projected[base : base + WIDTH], gamma[:WIDTH])
            rows.extend(decoder.rope(normalized, table[position]))
        normalized = decoder.norm(projected[:WIDTH], [word ^ 0x8000 for word in gamma[:WIDTH]])
        key.extend(decoder.rope(normalized, table[position]))
        value.extend(encoding.round_bf16_bits(Fraction(-dot, 65536)) for dot in dots[:WIDTH])
    return query[0] + query[1], key, value


def fixture_scores(query, key):
    """Head-major, then query position, then increasing visible key position."""
    math = decoder.scalar_owner()
    alpha = math.rsqrt_f32(math.round_f32(WIDTH))
    scores = []
    for head in range(2):
        for position in range(len(TOKENS)):
            start = (head * len(TOKENS) + position) * WIDTH
            q = query[start : start + WIDTH]
            for j in range(position + 1):
                k = key[j * WIDTH : (j + 1) * WIDTH]
                dot = decoder.dot32(q, k)
                scores.append(decoder._r16(decoder._op32(decoder._promote(decoder._r16(dot)), alpha, "mul")))
    return alpha, scores


def fixture_attention(scores, value):
    """Contract each visible softmax row against the original verified V geometry."""
    probabilities, context = [], []
    start = 0
    for _head in range(2):  # Both query heads share the fixture's only KV head.
        for visible in range(1, len(TOKENS) + 1):
            end = start + visible
            row = decoder.softmax(scores[start:end])
            probabilities.extend(row)
            for coordinate in range(WIDTH):
                column = value[coordinate : visible * WIDTH : WIDTH]
                context.append(decoder._r16(decoder.dot32(row, column)))
            start = end
    return probabilities, context


def singleton_o_witness(table):
    """Return the four exact column partials for public token 0 at O row 130."""
    _, _, value = fixture_outputs(table, tokens=(0,))
    # A one-key softmax is exactly one. Both query heads use the same V head.
    activation = [encoding.q8_i64(encoding.decode_bf16(word).value) for word in value] * 2
    products = [weight * word for weight, word in zip(fixture_matrix()[130], activation)]
    return [sum(products[start : start + 64]) for start in range(0, SIDE, 64)]


def main():
    table = decoder.rotary_coefficients(SimpleNamespace(width=WIDTH, theta=THETA))
    print("table:", digest(coefficient_words(table)))
    query, key, value = fixture_outputs(table)
    for label, words in zip(("Q", "K", "V"), (query, key, value)):
        print(f"{label}: {digest(words)} ({len(words)} words)")
    alpha, scores = fixture_scores(query, key)
    print(f"alpha: 0x{alpha:08x}")
    print(f"scores: {digest(scores)} ({len(scores)} words, {len(scores) * WIDTH} ordered products)")
    for start in range(0, len(scores), 8):
        print("    " + ", ".join(f"0x{word:04x}" for word in scores[start : start + 8]) + ",")
    probabilities, context = fixture_attention(scores, value)
    print(f"probabilities: {digest(probabilities)} ({len(probabilities)} words)")
    for start in range(0, len(probabilities), 8):
        print("    " + ", ".join(f"0x{word:04x}" for word in probabilities[start : start + 8]) + ",")
    print(f"context: {digest(context)} ({len(context)} words)")
    partials = singleton_o_witness(table)
    dot = sum(partials)
    centered = encoding.centered_reply(dot % encoding.BABYBEAR)
    wide_word = encoding.round_bf16_bits(Fraction(dot, 65536))
    field_word = encoding.centered_reply_to_bf16_bits(dot % encoding.BABYBEAR)
    print(f"O range witness (token 0, position 0, row 130): {partials}")
    print(
        f"    signed dot {dot}, BF16 0x{wide_word:04x}; "
        f"centered {centered}, BF16 0x{field_word:04x}"
    )
    print("[")
    for pair in table:
        print("    [")
        for row in pair:
            print("        [")
            for start in range(0, WIDTH // 2, 8):
                print("            " + ", ".join(f"0x{word:04x}" for word in row[start : start + 8]) + ",")
            print("        ],")
        print("    ],")
    print("]")


if __name__ == "__main__":
    main()
