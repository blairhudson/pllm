"""CPU audit of the matched-support secret L2 term in the joint Q54 bound.

Run with PYTHONPATH=python and OPENBLAS_NUM_THREADS=1:
    python -B -m examples.benchmarks.openfhe_q54_execution_error_rms_tail

Assume each coefficient of one real secret s is independently uniform on
{-1, 0, 1}. The public source pin checks the configured ternary distribution;
this calculation does not attest to a sampler, seed, deployment, or key.

For m selected odd roots with no conjugate pair, let A stack the real and
imaginary evaluation rows for powers j=0,...,N-1. The sums of exp(pi*i*k*j/N)
vanish for nonzero even k modulo 2N by the geometric series. Apply this to
root-exponent differences and sums using the trig product identities: all
cross terms vanish, each row has squared norm N/2, and AA^T=(N/2)I.
Conjugating a support negates just its imaginary rows, preserving the norm.

For a uniform ternary coefficient, E exp(t*s_j)=(1+2 cosh(t))/3 <= exp(t²/3).
For k>=1 the ratio of t^(2k) coefficients (right/left) is
3(2k)!/(2*3^k*k!), starting at 1 and growing by (2k+1)/3. With an independent
standard Gaussian g in 2m dimensions, linearize exp(lambda*||As||²) as
E_g exp(sqrt(2*lambda)*g^T As). Coefficient independence bounds its expectation
over s by E_g exp((2*lambda/3)*||A^Tg||²)=(1-2*lambda*N/3)^(-m).
For x=3C²/(2N*m)>1, Chernoff at lambda=(3/(2N))*(1-1/x) and a union bound
over the distinct supports give P(max ||As|| > C) <= 4096 exp(-m*(x-1-ln x)).
Neither the roots nor the supports need to be independent. This is a bound
per distinct secret for this term only; all other joint hypotheses remain.
"""

from dataclasses import dataclass
from fractions import Fraction as F
from hashlib import sha256
from math import ceil, floor
from pathlib import Path

import numpy as np

from examples.benchmarks import openfhe_q54_error_bound as public
from examples.benchmarks import openfhe_q54_execution_error_rms_joint as joint


N, WIDTH, ROWS, FEATURES, SUPPORT_SIZE = 131072, 1024, 4, 64, 896
ORBIT, PERIOD = N // 2, WIDTH * ROWS
PHASES = ((4, 4), (1, 5), (1, 6))
UNION_BITS = 12
DISTINCT = 1 << UNION_BITS
TARGET_BITS = 40
CAPS = (10000, 10131, 10132, 10163, 10164, 12500)
OPENFHE = "b59e1f291965f14fbee5172cd83a20f5b856204f"
_NATIVE = Path(__file__).resolve().parents[2] / "benchmarks/native/openfhe_refresh"
_SOURCE_PINS = (
    ("constexpr uint32_t refresh_slots =", ";", "84a95982d5bffc530339df149f08f4cc8ac8729af6475e5fe4251c5450b7ddc0"),
    ("CryptoContext<DCRTPoly> refresh_context(", "\n}", "e7fe4019b772a7de96937ca239db0bd476fae24286359c1dbd2bb5dfc6c88b66"),
    ("constexpr uint32_t composed_ring =", ";", "2533899424a7d1594cc0ecfd3cdb4936a619d3f86cc711c3550617c3a10f29b9"),
    ("constexpr RefreshProfile continuation_extra_tower_profile", "\n}",
     "0400dc7aeea3cdc4d3db94a60519798f8e46f7a72dcafe6af41d4715072eeb30"),
    ("[[maybe_unused]] GeneratedQ54Plan read_generated_q54_plan(", "\n    check_continuation_scales(context, profile.scale_modulus);",
     "1bca14bb4163572008672fd5b6cce5b8346d013e1a377510bff293ca92f2152c"),
)


def check_source(provider, readme):
    """Pin public Q54 ring, batch size, and configured secret distribution."""
    public.require(type(provider) is str and type(readme) is str, "expected public Q54 source text")
    for start, end, digest in _SOURCE_PINS:
        begin = provider.find(start)
        finish = provider.find(end, begin + len(start))
        public.require(provider.count(start) == 1 and finish >= 0
                       and sha256(provider[begin:finish + len(end)].encode()).hexdigest() == digest,
                       f"Q54 tail source pin differs: {start}")
    prefix = 'test "$(git -C "$work/source" rev-parse HEAD)" = '
    public.require([line for line in readme.splitlines() if line.startswith(prefix)] == [prefix + OPENFHE],
                   "Q54 tail upstream source pin differs")


def root_exponents():
    """Physical slot i uses exponent 5^i modulo 2N; its mate uses -5^i."""
    roots = np.fromiter((pow(5, slot, 2 * N) for slot in range(ORBIT)), dtype=np.int64, count=ORBIT)
    mates = 2 * N - roots
    # The two disjoint classes exhaust all odd exponents; this proves the
    # sum/difference conditions used in the orthogonality argument.
    public.require(np.array_equal(np.sort(roots), np.arange(1, 2 * N, 4))
                   and np.array_equal(np.sort(mates), np.arange(3, 2 * N, 4)),
                   "Q54 physical root orbit or conjugate classes differ")
    return roots, mates


@dataclass(frozen=True)
class SupportAudit:
    per_prefix: tuple[int, ...]
    distinct: int
    replicas: int
    roots_per_support: int


def audit_supports():
    """Verify exact sets across selected destinations, replicas, and phases."""
    public.require((public.N, joint.U.HIDDEN, joint.U.FEATURES, joint.U.TWO_DECODE_SHAPES)
                   == (N, SUPPORT_SIZE, FEATURES, PHASES), "Q54 matched-support geometry differs")
    roots, mates = root_exponents()
    logical = np.arange(SUPPORT_SIZE)
    keys = {}
    counts = []
    for rows, _ in PHASES:
        phase_count = 0
        for replica in range(ORBIT // PERIOD):
            for feature in range(FEATURES):
                channel = 8 * feature + 1
                for row in range(rows):
                    destination = replica * PERIOD + ROWS * channel + row
                    slots = joint.physical_support(destination, rows)
                    # Independently construct one root per logical feature,
                    # advancing to the next physical replica on channel wrap.
                    expected = ((replica + (logical < channel)) * PERIOD + ROWS * logical + row) % ORBIT
                    public.require(slots.shape == (SUPPORT_SIZE,) and slots.dtype.kind in "iu"
                                   and np.array_equal(np.sort(slots), np.sort(expected)),
                                   "Q54 matched support differs")
                    exponents = np.sort(roots[slots])
                    public.require(np.all(np.diff(exponents) > 0)
                                   and np.array_equal(np.sort(mates[slots]), 2 * N - exponents[::-1]),
                                   "Q54 root support or conjugate pairing differs")
                    # Use full canonical sets, retaining exact equality rather
                    # than counting destinations or relying on digest equality.
                    identity = replica, feature, row
                    key = exponents.tobytes()
                    public.require(keys.setdefault(key, identity) == identity,
                                   "distinct Q54 destinations share a support")
                    phase_count += 1
        counts.append(phase_count)
    public.require(tuple(counts) == (4096, 1024, 1024) and len(keys) == DISTINCT,
                   "Q54 distinct support union differs")
    return SupportAudit(tuple(counts), len(keys), ORBIT // PERIOD, SUPPORT_SIZE)


def _atanh_log(value):
    """Directed ln(value) for 1 <= value <= 2, using 40 rational terms."""
    z = (value - 1) / (value + 1)
    square = z**2
    power = z
    total = F(0)
    terms = 40
    for k in range(terms):
        total += 2 * power / (2 * k + 1)
        power *= square
    # Replace all omitted odd denominators by the smallest.
    return total, total + 2 * power / ((2 * terms + 1) * (1 - square))


def log_bounds(value):
    """Exact rational lower and upper bounds for ln(value), value >= 1."""
    x = _exact(value)
    public.require(x >= 1, "directed log requires an exact argument >= 1")
    exponent = x.numerator.bit_length() - x.denominator.bit_length()
    scale = 1 << exponent
    if x < scale:
        exponent -= 1
        scale //= 2
    lo, hi = _atanh_log(x / scale)
    lo2, hi2 = _atanh_log(F(2))
    return lo + exponent * lo2, hi + exponent * hi2


def _exact(value):
    public.require(type(value) in (int, F), "expected an exact nonnegative rational")
    if type(value) is F:
        n, d = value.as_integer_ratio()
        public.require(type(n) is int and type(d) is int and n >= 0 and d > 0,
                       "expected an exact nonnegative rational")
        snapshot = F(n, d)
        public.require(snapshot.as_integer_ratio() == (n, d), "expected a canonical rational")
        return snapshot
    public.require(value >= 0, "expected an exact nonnegative rational")
    return F(value)


def chernoff_bits(cap):
    """Enclose the Chernoff/union exponent after clipping at zero.

    Only the lower endpoint bounds -log2(actual failure probability).
    """
    x = 3 * _exact(cap)**2 / (2 * N * SUPPORT_SIZE)
    if x <= 1:
        return F(0), F(0)
    ln_x_lower, ln_x_upper = log_bounds(x)
    ln2_lower, ln2_upper = log_bounds(2)
    # The exact cardinality (2^12) contributes exactly 12 bits.
    lo = max(F(0), SUPPORT_SIZE * (x - 1 - ln_x_upper) / ln2_upper - UNION_BITS)
    hi = max(F(0), SUPPORT_SIZE * (x - 1 - ln_x_lower) / ln2_lower - UNION_BITS)
    return lo, hi


def _tail_minimum():
    lo, hi = 0, 1
    while chernoff_bits(hi)[0] < TARGET_BITS:
        hi *= 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if chernoff_bits(mid)[0] >= TARGET_BITS:
            hi = mid
        else:
            lo = mid
    # The exact rate is monotone, so directed bounds on the adjacent
    # integers suffice even if intermediate lower estimates are ambiguous.
    public.require(chernoff_bits(lo)[1] < TARGET_BITS, "could not separate the lower tail boundary")
    return hi


@dataclass(frozen=True)
class Probe:
    cap: F
    arithmetic: joint.Comparison
    bits_lower: F


@dataclass(frozen=True)
class Replay:
    supports: SupportAudit
    joint_limit: F
    first_tail_cap: int
    probes: tuple[Probe, ...]

    @property
    def integer_overlap(self):
        upper = floor(self.joint_limit)
        return (self.first_tail_cap, upper) if self.first_tail_cap <= upper else None


def replay(caps=CAPS):
    """Replay exact arithmetic gates and the directed tail on matched supports."""
    caps = tuple(map(_exact, caps))
    check_source((_NATIVE / "provider_probe.cpp").read_text(), (_NATIVE / "README.md").read_text())
    supports = audit_supports()
    joint_limit = joint.secret_limit()
    probes = tuple(Probe(cap, joint.compare(cap), chernoff_bits(cap)[0]) for cap in caps)
    return Replay(supports, joint_limit, _tail_minimum(), probes)


def main():
    report = replay()
    supports = report.supports
    print(f"Q54 CPU audit: N={N}, OpenFHE {OPENFHE}, IID uniform ternary coefficient hypothesis.")
    print(f"Supports per prefix {supports.per_prefix}; {supports.replicas} physical replicas, "
          f"{supports.distinct} distinct sets of {supports.roots_per_support} roots up to conjugation.")
    for probe in report.probes:
        units = floor(1000 * probe.bits_lower)
        print(f"C={probe.cap}: arithmetic {'PASS' if probe.arithmetic.passes else 'NOT CERTIFIED'}, "
              f"selected V <= {ceil(10**12 * probe.arithmetic.selected_radius)}e-12, "
              f"failure exponent >= {units // 1000}.{units % 1000:03d} bits per distinct secret.")
    print(f"Arithmetic cap floor in 1e-6 units: {floor(report.joint_limit * 10**6)}; "
          f"{TARGET_BITS}-bit integer overlap: {report.integer_overlap}.")
    print("Tail applies only to matched secret L2. Other joint hypotheses remain; no whole-session claim.")


if __name__ == "__main__":
    main()
