"""Generated ROSETTA bridge oracle. No cryptography, transport, or sampler.

Only this public test oracle sees both phase shares or both key domains.
The reference transcript models a future protected function's public
boundary, not privacy or secure erasure in Python.
"""

from dataclasses import dataclass, replace
from fractions import Fraction
from math import ceil

from benchmarks.research.rosetta_guarded_q25 import (
    FORWARD_WIDTH, MAX_FORWARD_NORM, MAX_RING_NORM, PBS_ERROR, Q25,
    GuardInputs, admitted, floor_reference,
)

M = 1152921504606584833
N = 65536
ALIGNMENT = -16370  # -2 * (Q25 / 4096) + 14
RAW_CODE = 11705 * 2
ALIGNED_CODE = RAW_CODE + ALIGNMENT
BOTTOM_BOUND = Fraction("6.272")  # Conditional keyed bottom-M ledger.
ROUND_BOUND = Fraction(1, 2)
OUTPUT_LIMIT = 190 - BOTTOM_BOUND - ROUND_BOUND


@dataclass(frozen=True)
class Binding:
    request: str
    source: str
    lane: int
    context: str
    source_key: str
    target_key: str
    source_modulus: int
    target_modulus: int


FIXTURE = Binding(
    "generated-odd-m-v1/request-0", "generated-odd-m-v1/source-0", 0,
    "generated-odd-m-v1/dense-ckks", "synthetic/dense", "synthetic/forward", M, Q25,
)


def extract_constant(body, mask):
    """Coefficient BA; phase b + a·s under unchanged dense secret order."""
    if len(body) != N or len(mask) != N:
        raise ValueError("wrong dense geometry")
    if any(not 0 <= word < M for poly in (body, mask) for word in poly):
        raise ValueError("noncanonical dense coefficient")
    return body[0], (mask[0], *(-word % M for word in reversed(mask[1:])))


def phase_share(body_share, extracted_mask, secret_share):
    if len(extracted_mask) != N or len(secret_share) != N:
        raise ValueError("wrong share geometry")
    if not 0 <= body_share < M or any(not 0 <= x < M for x in secret_share):
        raise ValueError("noncanonical phase input")
    return (body_share + sum(a * s for a, s in zip(extracted_mask, secret_share, strict=True))) % M


def oracle_only_round(left, right):
    """Ideal secret function on public test data; no party may call this in vivo."""
    if not (0 <= left < M and 0 <= right < M):
        raise ValueError("noncanonical phase share")
    phase = left + right
    if phase >= M:
        phase -= M
    return ((2 * Q25 * phase + M) // (2 * M)) % Q25


def oracle_only_seal(left, right, mask, key, noise):
    """Test-only B-A·s convention. No sampling, security or runtime interface."""
    if (len(mask) != FORWARD_WIDTH or len(key) != FORWARD_WIDTH
        or any(not 0 <= a < Q25 for a in mask)
        or any(s not in (-1, 0, 1) for s in key)
        or sum(abs(s) for s in key) > MAX_FORWARD_NORM):
        raise ValueError("wrong synthetic output geometry")
    phase = oracle_only_round(left, right) + ALIGNMENT
    body = (phase + noise + sum(a * s for a, s in zip(mask, key, strict=True))) % Q25
    return (*mask, body)


def guard(output_bound):
    if output_bound < 0:
        return False
    radius = ceil(BOTTOM_BOUND + ROUND_BOUND + output_bound)
    return admitted(ALIGNED_CODE, GuardInputs(MAX_FORWARD_NORM, MAX_RING_NORM, radius))


class Refused(ValueError):
    """Fixed refusal: no role data, binding mismatch position, or phase."""


class FixtureTranscript:
    """Single issued fixture only. New Python objects are new test worlds.

    The public transcript contains binding and fixed lifecycle events. The
    sealed Q25 result is handed off separately, after modeled retirement.
    """

    def __init__(self):
        self._live = True

    def consume(self, supplied, output_bound, left, right, mask, key, noise):
        if not self._live:
            raise Refused("bridge refused")
        self._live = False  # Burn this fixture even on wrong binding or failure.
        if supplied != FIXTURE or not guard(output_bound) or abs(noise) > output_bound:
            raise Refused("bridge refused")
        try:
            sealed = oracle_only_seal(left, right, mask, key, noise)
        except ValueError:
            raise Refused("bridge refused") from None
        # No share or key fields retained in the reference owner. Retirement
        # is an event in the contract, not an erasure claim about oracle inputs.
        return (FIXTURE, "consumed", "owners-retired", "q25-handoff"), sealed


def self_check():
    # Independent negacyclic oracle: a_i s_j contributes with a minus sign
    # when exponent i+j wraps by N. Fixed sparse values in dense geometry.
    terms_a = {0: 11, 1: -23, N - 2: 41, N - 1: -31}
    terms_s = {0: -1, 1: 1, 2: -1, N - 1: 1}
    product = sum(
        a * s * (1 if i + j == 0 else -1)
        for i, a in terms_a.items() for j, s in terms_s.items()
        if (i + j) % N == 0
    )
    ideal = Fraction(11705, 4096) * Q25 / 4096
    assert ideal == RAW_CODE and RAW_CODE - 16384 == 7026 and ALIGNED_CODE == 7040
    assert ((RAW_CODE - 16384 + 128) // 4096) == ((ALIGNED_CODE + 128) // 4096) == 1
    desired = round(ideal * M / Q25)
    body = ((desired - product) % M,) + (0,) * (N - 1)
    mask = tuple(terms_a.get(i, 0) % M for i in range(N))
    left_key = tuple((M - 7 * i - 1) % M for i in range(N))
    right_key = tuple((terms_s.get(i, 0) - left_key[i]) % M for i in range(N))
    b, a = extract_constant(body, mask)
    assert (a[0], a[1], a[2], a[-1]) == (11, 31, M - 41, 23)
    left = phase_share(M - 1, a, left_key)
    right = phase_share((b + 1) % M, a, right_key)
    assert (left + right) % M == (body[0] + product) % M == desired

    # Fraction + nearest-even is an independent oracle here: odd M forbids
    # exact half-ties for integer phase inputs, including at the cyclic edge.
    for code in (0, 1, RAW_CODE, Q25 // 2 - 1, Q25 // 2, Q25 - 1):
        boundary = ((2 * code + 1) * M) // (2 * Q25)
        for phase in (boundary, boundary + 1):
            centered = phase if phase <= M // 2 else phase - M
            expected = round(Fraction(centered * Q25, M)) % Q25
            assert oracle_only_round(0, phase) == expected
            assert oracle_only_round(M - 1, (phase + 1) % M) == expected
        assert oracle_only_round(0, boundary) == code
        assert oracle_only_round(0, boundary + 1) == (code + 1) % Q25
    assert oracle_only_round(0, 0) == oracle_only_round(M - 1, 1) == 0

    output_mask = (Q25 - 7, 33) + (0,) * (FORWARD_WIDTH - 2)
    output_key = (-1, 1) + (0,) * (FORWARD_WIDTH - 2)
    for noise in (-183, 0, 183):
        owner = FixtureTranscript()
        trace, sealed = owner.consume(FIXTURE, OUTPUT_LIMIT, left, right, output_mask, output_key, noise)
        assert trace == (FIXTURE, "consumed", "owners-retired", "q25-handoff")
        assert sealed[:-1] == output_mask
        assert (sealed[-1] + output_mask[0] - output_mask[1]) % Q25 == (round(ideal) - 16370 + noise) % Q25
        expect_refusal(owner, FIXTURE, OUTPUT_LIMIT, left, right, output_mask, output_key, noise)

    assert PBS_ERROR == 833 and 190 + PBS_ERROR < 1024 == 191 + PBS_ERROR
    assert guard(OUTPUT_LIMIT) and not guard(OUTPUT_LIMIT + Fraction(1, 1000))
    for sign in (-1, 1):
        assert floor_reference(ALIGNED_CODE, sign * 190, -sign * PBS_ERROR, 0) == 4096
    assert floor_reference(ALIGNED_CODE, 191, -PBS_ERROR, 0) != 4096
    substitutions = {
        "request": "other", "source": "other", "lane": 1, "context": "other",
        "source_key": "other", "target_key": "other", "source_modulus": M - 2,
        "target_modulus": Q25 // 2,
    }
    for field, wrong in substitutions.items():
        owner = FixtureTranscript()
        expect_refusal(owner, replace(FIXTURE, **{field: wrong}), OUTPUT_LIMIT, left, right, output_mask, output_key, 0)
        expect_refusal(owner, FIXTURE, OUTPUT_LIMIT, left, right, output_mask, output_key, 0)
    for bound, first_share, noise in ((OUTPUT_LIMIT, M, 0), (OUTPUT_LIMIT, left, 184),
                                      (OUTPUT_LIMIT + 1, left, 0)):
        owner = FixtureTranscript()
        expect_refusal(owner, FIXTURE, bound, first_share, right, output_mask, output_key, noise)
        expect_refusal(owner, FIXTURE, OUTPUT_LIMIT, left, right, output_mask, output_key, 0)


def expect_refusal(owner, *args):
    try:
        owner.consume(*args)
    except Refused as error:
        assert str(error) == "bridge refused"
    else:
        raise AssertionError("expected bridge refusal")


if __name__ == "__main__":
    self_check()
    print("generated split-owner bridge oracle and transcript controls passed")
