"""Exact, public reference for the directly generated ROSETTA two-LUT guard.

No ciphertexts or sampling. The tail calculation assumes fresh, conditionally
centered Gaussian-table draws (variance <= 11, support +/-39) and fresh
independent uniform KSK masks with a nonempty selected set per epoch.
Epoch two must satisfy these assumptions conditional on epoch one's history.
The two tail budgets union to 2^-41 without conditioning on success.
"""

from dataclasses import dataclass
from fractions import Fraction
from math import ceil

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
    print("guarded Q25 reference passed: 8192 inputs, bound 833, ingress 190 accepted / 191 refused")
