"""Exact, public reference for the directly generated ROSETTA two-LUT guard.

Deterministic word and custody controls only; no key provisioning or sampling.
The tail calculation assumes fresh, conditionally
centered Gaussian-table draws (variance <= 11, support +/-39) and fresh
independent uniform KSK masks with a nonempty selected set per epoch.
Epoch two must satisfy these assumptions conditional on epoch one's history.
The two tail budgets union to 2^-41 without conditioning on success.

Pinned OpenFHE v1.6.1 audit: the sigma=3.19 Peikert table has
ceil(3.19 * 12.00610553538285) = 39 entries per sign. Its ideal real-uniform
inversion law is symmetric with variance < 11. The implementation uses
std::uniform_real_distribution<double>, rounded table/threshold arithmetic
and a shared thread-local PRNG stream. Source shape alone does not prove
exact centering or an independent conditional law for that finite stream.
No finite-sampler drift budget is claimed; the tail bound remains conditional.
In the ideal model, rotation digits depend only on prior rows, selected
ordinals are fixed before KSK draws, and at least one independent uniform
KSK mask makes every switched mask residue uniform mod 1024. This last
claim is before conditioning on terminal success or on the sampled masks.
"""

from dataclasses import dataclass, replace
from fractions import Fraction
from hashlib import sha256
from math import ceil
from struct import pack

Q25 = 1 << 25
RING_Q = 18014398509404161
GRID = 4096
N, FORWARD_WIDTH = 2048, 1305
BETA = 128
FAMILY_OFFSET = 2944
MAX_FORWARD_NORM, MAX_RING_NORM = 1000, 1500
DIGIT_BOUND = 1 << 17
GAUSSIAN_VARIANCE = 11
GAUSSIAN_SUPPORT = 39
PBS_ERROR = 833
INGRESS_LIMIT = 190
SCALE = Fraction(Q25, RING_Q)
TAIL_LOG_UPPER = 43 * Fraction(693147180560, 10**12)


@dataclass(frozen=True)
class GuardInputs:
    forward_norm: int
    ring_norm: int
    ingress_bound: int


def pbs_bound(forward_norm, ring_norm, stochastic_budget):
    """Check a proposed two-sided 2^-42 tail budget by exact arithmetic."""
    if not 0 <= forward_norm <= FORWARD_WIDTH or not 0 <= ring_norm <= N:
        raise ValueError("invalid ternary norm")
    rotation_variance = GAUSSIAN_VARIANCE * SCALE**2 * (
        1 + FORWARD_WIDTH * 8 * N * (2 * DIGIT_BOUND)**2
    )
    ksk_variance = Fraction(GAUSSIAN_VARIANCE * 7 * N, 1024**2)
    return_variance = Fraction(forward_norm * (1024**2 - 1), 12 * 1024**2)
    variance = rotation_variance + ksk_variance + return_variance
    # Each centered contribution has magnitude <= 1/2 Q25 unit.
    assert 2 * DIGIT_BOUND * GAUSSIAN_SUPPORT * SCALE < Fraction(1, 2)
    assert Fraction(GAUSSIAN_SUPPORT, 1024) < Fraction(1, 2)
    t = Fraction(stochastic_budget)
    if t <= 0 or t**2 < 2 * TAIL_LOG_UPPER * (variance + t / 6):
        raise ValueError("insufficient stochastic budget")
    # Omitted digits are adaptive; charge their full signed-support bound.
    omitted = 2 * forward_norm * DIGIT_BOUND * (1 + ring_norm) * SCALE
    # Q -> 2^35: allow one whole 2^35 code per binary64-rounded word.
    # 2^35 -> Q25: charge the body and the mean of mask half-up rounding.
    q35_rounding = Fraction(1 + ring_norm, 1024)
    q25_rounding = Fraction(1, 2) + Fraction(forward_norm, 2048)
    lut_encoding = Q25 * Fraction(RING_Q % Q25, RING_Q)
    return ceil(omitted + q35_rounding + q25_rounding + lut_encoding + t)


def f1(index):
    return -1024 if index < 2048 else 1024


def f2(index):
    if index < 1024:
        return -2048 - index
    if index < 3072:
        return index
    return 2048 - index


def distance(index, thresholds):
    return min(min((index - edge) % GRID, (edge - index) % GRID) for edge in thresholds)


def passes_thresholds(phase, ingress_bound, first_pbs_bound):
    x = (phase + BETA) % GRID
    z = (x - f1(x)) % GRID
    return (
        ingress_bound < distance(x, (0, 2048))
        and ingress_bound + first_pbs_bound < distance(z, (1024, 3072))
    )


def admitted(phase, inputs):
    if (
        not 0 <= phase < Q25
        or phase % GRID != FAMILY_OFFSET
        or not 0 <= inputs.forward_norm <= MAX_FORWARD_NORM
        or not 0 <= inputs.ring_norm <= MAX_RING_NORM
        or inputs.ingress_bound < 0
    ):
        return False
    # Freeze the budget at the declared norm ceilings, before either draw.
    bound = pbs_bound(MAX_FORWARD_NORM, MAX_RING_NORM, 97)
    return passes_thresholds(phase, inputs.ingress_bound, bound)


def floor_reference(phase, ingress_error, first_pbs_error, second_pbs_error):
    """Exact signed ideal LUT values plus stipulated integer errors."""
    shifted = (phase + BETA + ingress_error) % Q25
    first = (shifted - f1(shifted % GRID) - first_pbs_error) % Q25
    return (first - f2(first % GRID) - second_pbs_error) % Q25


def ring_lut(lut):
    # Encode one signed half and let the odd ring supply the other half.
    scale = RING_Q // Q25
    return tuple(lut(i) * scale % RING_Q for i in range(GRID // 2))


def centered(word, modulus):
    return (word + modulus // 2) % modulus - modulus // 2


def canonical(words, width):
    if len(words) != width or any(type(word) is not int or not 0 <= word < Q25 for word in words):
        raise ValueError("invalid Q25 frame")
    return tuple(words)


def subtract(left, right):
    return tuple((a - b) % Q25 for a, b in zip(left, right, strict=True))


def low12(words):
    return tuple(word % GRID for word in words)


def add_beta(words):
    return (*words[:-1], (words[-1] + BETA) % Q25)


def minus_phase(words, signed_key):
    return (words[-1] - sum(a * s for a, s in zip(words[:-1], signed_key, strict=True))) % Q25


def frame_digest(words):
    return sha256(pack(f"<{len(words)}Q", *words)).digest()


@dataclass(frozen=True)
class Epoch:
    request: bytes
    key_id: bytes
    number: int
    operation: str
    predecessor: bytes
    input_digest: bytes


class OwnerReference:
    """One trusted test owner; exact oracle outputs and retirement are modeled receipts."""

    def __init__(self, request, key_id, signed_key):
        self._request = request
        self._key_id = key_id
        self._key = tuple(signed_key)
        self._state = "ingress"
        self._number = 1
        self._ring_ids = set()
        self._predecessor = bytes(32)
        self._words = None
        self.final_openings = 0

    def _consume(self, state):
        previous, self._state = self._state, "burned"
        if previous != state:
            raise ValueError("out-of-order or replayed owner operation")

    def admit(self, nominal, words, key_id):
        self._consume("ingress")
        self._words = canonical(words, FORWARD_WIDTH + 1)
        if (key_id != self._key_id or len(self._key) != FORWARD_WIDTH
                or any(s not in (-1, 0, 1) for s in self._key)):
            raise ValueError("wrong forward key")
        error = centered(minus_phase(self._words, self._key) - nominal, Q25)
        if not admitted(nominal, GuardInputs(sum(map(abs, self._key)), MAX_RING_NORM, abs(error))):
            raise ValueError("refused ingress")
        self._target = nominal - FAMILY_OFFSET
        self._predecessor = frame_digest(self._words)
        self._words = add_beta(self._words)
        self._state = "begin"

    def begin(self, binding, words, draw):
        self._consume("begin")
        # Validate before invoking the test's abstract one-draw callback.
        words = canonical(words, FORWARD_WIDTH + 1)
        expected = Epoch(self._request, self._key_id, self._number,
                         ("f1", "f2")[self._number - 1], self._predecessor, frame_digest(self._words))
        if binding != expected or words != self._words:
            raise ValueError("wrong epoch binding or frame")
        ring_id, norm = draw()
        if not 0 <= norm <= MAX_RING_NORM or ring_id in self._ring_ids:
            raise ValueError("refused ring draw")
        self._ring_ids.add(ring_id)
        self._epoch = binding
        self._ring_id = ring_id
        self._state = "verify"

    def verify_return(self, binding, ring_id, words, exact_words, *,
                      rotation_retired, switch_retired, ordinals, exact_ordinals):
        self._consume("verify")
        words = canonical(words, FORWARD_WIDTH + 1)
        if (binding != self._epoch or ring_id != self._ring_id or not rotation_retired or not switch_retired
                or not exact_ordinals or ordinals != exact_ordinals
                or words != canonical(exact_words, FORWARD_WIDTH + 1)):
            raise ValueError("unverified epoch return")
        self._words = subtract(self._words, words)
        self._predecessor = frame_digest(words)
        self._number += 1
        self._state = "final" if self._number == 3 else "begin"

    def finish(self, words, exact_words, *, workers_retired):
        self._consume("final")
        words = canonical(words, FORWARD_WIDTH + 1)
        if not workers_retired or words != self._words or words != canonical(exact_words, FORWARD_WIDTH + 1):
            raise ValueError("unverified final ciphertext")
        self.final_openings += 1
        phase = minus_phase(words, self._key)
        nearest = (phase + GRID // 2) // GRID * GRID % Q25
        if abs(centered(phase - self._target, Q25)) > PBS_ERROR or nearest != self._target:
            raise ValueError("private final residual exceeded")
        self._state = "retire"

    def retire(self):
        self._consume("retire")
        self._key = ()
        self._words = None
        return "checked"


def check_word_reference():
    for lut in (f1, f2):
        half = ring_lut(lut)
        for i in range(GRID):
            encoded = half[i % N] if i < N else -half[i % N] % RING_Q
            signed = centered(encoded, RING_Q)
            assert 0 <= encoded < RING_Q
            assert signed == lut(i) * (RING_Q // Q25)
            assert (encoded + lut((i + N) % GRID) * (RING_Q // Q25)) % RING_Q == 0
            assert abs(Fraction(signed * Q25, RING_Q) - lut(i)) < 1
        # Initial polynomial coefficient i encodes LUT(body - i). Check
        # that multiplication by X^(-shift) exposes LUT(body - shift).
        for body in (0, 1023, 2048, GRID - 1):
            poly = tuple(lut((body - i) % GRID) * (RING_Q // Q25) % RING_Q for i in range(N))
            for shift in range(GRID):
                source = shift % N
                sign = -1 if (source - shift) // N % 2 else 1
                assert sign * poly[source] % RING_Q == lut((body - shift) % GRID) * (RING_Q // Q25) % RING_Q

    # Small signed key for exhaustive algebra, including both mask and body wraps.
    key = (-1, 0, 1)

    def fixture(mask, phase):
        return (*mask, (phase + sum(a * s for a, s in zip(mask, key))) % Q25)

    for k in range(Q25 // GRID):
        nominal = FAMILY_OFFSET + GRID * k
        for ingress, e1, e2 in ((-190, 833, 833), (0, 0, 0), (190, -833, -833)):
            x = add_beta(fixture((Q25 - 1, k, 321), nominal + ingress))
            x_index = minus_phase(x, key) % GRID
            assert minus_phase(low12(x), key) % GRID == x_index
            r1 = fixture((2, Q25 - 7, 628), f1(x_index) + e1)
            u = subtract(x, r1)
            u_index = minus_phase(u, key) % GRID
            assert low12(u) == tuple((a - b) % GRID for a, b in zip(low12(x), low12(r1)))
            assert minus_phase(low12(u), key) % GRID == u_index
            r2 = fixture((Q25 - 123, 44, 0), f2(u_index) + e2)
            final = subtract(u, r2)
            assert minus_phase(final, key) == floor_reference(nominal, ingress, e1, e2)
            assert centered(minus_phase(final, key) - GRID * k, Q25) == -e2
    assert add_beta((0, Q25 - BETA)) == (0, 0)
    assert centered(Q25 // 2, Q25) == -Q25 // 2


def check_owner_reference():
    key_id = b"forward"
    request = b"one-use"
    key = (1,) * MAX_FORWARD_NORM + (0,) * (FORWARD_WIDTH - MAX_FORWARD_NORM)
    zero_mask = (0,) * FORWARD_WIDTH
    nominal = FAMILY_OFFSET + 17 * GRID
    w1 = (*zero_mask, 1024 - PBS_ERROR)
    w2 = (*zero_mask, 3071 + PBS_ERROR)
    ordinals = (100, 444233)

    def refuses(action):
        try:
            action()
        except ValueError:
            return
        raise AssertionError("accepted refused owner operation")

    def setup(error=INGRESS_LIMIT, signed_key=key):
        owner = OwnerReference(request, key_id, signed_key)
        return owner, (*zero_mask, nominal + error)

    def admitted_owner(error=INGRESS_LIMIT):
        owner, ingress = setup(error)
        owner.admit(nominal, ingress, key_id)
        x = add_beta(ingress)
        return owner, x, Epoch(request, key_id, 1, "f1", frame_digest(ingress), frame_digest(x))

    draws = []

    def draw(number, norm=MAX_RING_NORM):
        draws.append(number)
        return number, norm

    def returned(owner, epoch, ring, words, **changes):
        args = dict(rotation_retired=True, switch_retired=True, ordinals=ordinals, exact_ordinals=ordinals)
        owner.verify_return(epoch, ring, words, w1 if ring == 1 else w2, **(args | changes))

    def stage_two():
        owner, x, first = admitted_owner()
        owner.begin(first, x, lambda: draw(1))
        returned(owner, first, 1, w1)
        assert owner.final_openings == 0
        u = subtract(x, w1)
        return owner, u, Epoch(request, key_id, 2, "f2", frame_digest(w1), frame_digest(u))

    def final_stage():
        owner, u, second = stage_two()
        owner.begin(second, u, lambda: draw(2))
        returned(owner, second, 2, w2)
        return owner, subtract(u, w2)

    owner, final = final_stage()
    assert owner.final_openings == 0 and draws == [1, 2]
    assert owner.finish(final, final, workers_retired=True) is None
    assert owner.final_openings == 1 and owner.retire() == "checked"
    refuses(lambda: owner.finish(final, final, workers_retired=True))
    refuses(owner.retire)

    admitted_owner(-190)
    for error, signed_key in ((-191, key), (191, key), (0, (*key[:-1], 1))):
        owner, words = setup(error, signed_key)
        refuses(lambda: owner.admit(nominal, words, key_id))
        refuses(lambda: owner.admit(nominal, words, key_id))

    for changes in (dict(key_id=b"other"), dict(number=1), dict(operation="f1"),
                    dict(predecessor=bytes(32)), dict(input_digest=bytes(32)), dict(request=b"other")):
        owner, u, second = stage_two()
        before = len(draws)
        refuses(lambda: owner.begin(replace(second, **changes), u, lambda: draw(2)))
        refuses(lambda: owner.begin(second, u, lambda: draw(2)))
        assert len(draws) == before and owner.final_openings == 0

    for word in (1, Q25):
        owner, u, second = stage_two()
        before = len(draws)
        refuses(lambda: owner.begin(second, (word, *u[1:]), lambda: draw(2)))
        assert len(draws) == before

    for epoch_number, ring, norm in ((1, 1, 1501), (2, 2, 1501), (2, 1, 1500)):
        owner, words, epoch = admitted_owner() if epoch_number == 1 else stage_two()
        before = len(draws)
        refuses(lambda: owner.begin(epoch, words, lambda: draw(ring, norm)))
        refuses(lambda: owner.begin(epoch, words, lambda: draw(ring)))
        assert len(draws) == before + 1 and owner.final_openings == 0

    for changes in (dict(ordinals=ordinals[:-1]), dict(ordinals=(100, 444232)),
                    dict(switch_retired=False), dict(rotation_retired=False)):
        owner, u, second = stage_two()
        owner.begin(second, u, lambda: draw(2))
        refuses(lambda: returned(owner, second, 2, w2, **changes))
        refuses(lambda: returned(owner, second, 2, w2))
        refuses(lambda: owner.finish(subtract(u, w2), subtract(u, w2), workers_retired=True))
        refuses(owner.retire)
        assert owner.final_openings == 0

    for substitute in (False, True):
        owner, final = final_stage()
        # Preserve the phase while changing two canonical ciphertext words.
        wrong = (1, *final[1:-1], (final[-1] + 1) % Q25) if substitute else final
        if substitute:
            assert wrong != final and minus_phase(wrong, key) == minus_phase(final, key)
        refuses(lambda: owner.finish(wrong, final, workers_retired=substitute))
        refuses(owner.retire)
        assert owner.final_openings == 0

    for residual in (-834, -833, 833, 834):
        owner, u, second = stage_two()
        owner.begin(second, u, lambda: draw(2))
        target = 17 * GRID
        exact_return = (*zero_mask, (u[-1] - target - residual) % Q25)
        owner.verify_return(second, 2, exact_return, exact_return, rotation_retired=True, switch_retired=True,
                            ordinals=ordinals, exact_ordinals=ordinals)
        final = subtract(u, exact_return)
        assert minus_phase(final, key) == target + residual and owner.final_openings == 0
        if abs(residual) == 833:
            assert owner.finish(final, final, workers_retired=True) is None
            assert owner.retire() == "checked"
        else:
            refuses(lambda: owner.finish(final, final, workers_retired=True))
            refuses(owner.retire)
        refuses(lambda: owner.finish(final, final, workers_retired=True))
        assert owner.final_openings == 1


def check_reference():
    current_bound = pbs_bound(FORWARD_WIDTH, N, Fraction(1043, 10))
    guarded_bound = pbs_bound(MAX_FORWARD_NORM, MAX_RING_NORM, 97)
    assert (current_bound, guarded_bound) == (1414, 833)
    for phase in (6144, 2048, -6144, 18432):
        x = (phase + BETA) % GRID
        assert (x, (x - f1(x)) % GRID) == (2176, 1152)
        assert passes_thresholds(phase, 0, 127)
        assert not passes_thresholds(phase, 0, 128)
        assert not passes_thresholds(phase, 0, current_bound)
    for k in range(Q25 // GRID):
        phase = FAMILY_OFFSET + GRID * k
        assert admitted(phase, GuardInputs(1000, 1500, 190))
        assert not admitted(phase, GuardInputs(1000, 1500, 191))
        for ingress in (-190, 0, 190):
            for first_error in (-833, 0, 833):
                for second_error in (-833, 0, 833):
                    assert floor_reference(phase, ingress, first_error, second_error) == (
                        GRID * k - second_error
                    ) % Q25
    assert not admitted(FAMILY_OFFSET, GuardInputs(1001, 1500, 0))
    assert not admitted(FAMILY_OFFSET, GuardInputs(1000, 1501, 0))
    assert not admitted(FAMILY_OFFSET, GuardInputs(1000, 1500, -1))
    assert not admitted(FAMILY_OFFSET + 1, GuardInputs(1000, 1500, 0))
    # At the refused one-code increase, the upper edge actually changes LUT
    # branch. The lower edge is central but the symmetric guard refuses both.
    assert f2(1023) != 1023 and f2(1024) == 1024
    assert f2(3071) == 3071 and f2(3072) != 3072
    assert floor_reference(FAMILY_OFFSET, 191, -833, 0) != 0
    assert floor_reference(FAMILY_OFFSET, 190, -833, 0) == 0


if __name__ == "__main__":
    check_reference()
    check_word_reference()
    check_owner_reference()
    print("guarded Q25 reference passed: 8192 phases, exact LUT/word checks, one-use owner refusals")
