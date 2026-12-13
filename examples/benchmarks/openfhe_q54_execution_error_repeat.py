"""Generated CPU-only V half-repeat sensitivity for seed 643, 4/1/1.

Run from the repo root: PYTHONPATH=python python -B -m \
    examples.benchmarks.openfhe_q54_execution_error_repeat
Use --attention-mass 1 to reproduce the old conditional unit-mass arm.

Only multiplicative transport of the specified V errors is modeled. The
generated arm bounds perturbed attention coefficients through SSA138, with
fixed clear normalized projection weights. Earlier V lane/mask errors, V/O
encoding leakage, projection drift/rounding, and V-dependent additive
key-switch and rounding injections in the attention suffix are separate.
No linked residue, centered-wrap verification for either repeat placement,
client Decode, tail, or full resident-V/row bound is established here.
"""

import argparse
from dataclasses import dataclass
from fractions import Fraction as F
from functools import cache
from math import ceil, prod

import numpy as np

from benchmarks.research.rosetta_public_encoder import binary64
from examples.benchmarks import openfhe_q54_execution_error as base
from examples.benchmarks import openfhe_q54_execution_error_parameters as parameters
from examples.benchmarks import openfhe_q54_execution_error_prefix as prefix
from examples.benchmarks import openfhe_q54_execution_error_reciprocal as reciprocal
from examples.benchmarks import openfhe_q54_execution_error_routed as routed
from examples.benchmarks import openfhe_q54_execution_error_score as score
from examples.benchmarks import openfhe_q54_execution_error_window as window
from examples.benchmarks import openfhe_q54_execution_error_wrap as wrap


P, U = base.prior, base.upstream
N, ORBIT, PERIOD = base.N, base.N // 2, P.SLOTS
STRIDE, ROWS, FEATURES = P.STRIDE, P.ROWS, P.FEATURES
HALF = PERIOD // 2
ROUTES = tuple(range(0, STRIDE, ROWS))
SHAPES = ((4, 4), (1, 5), (1, 6))
GATE = F(1, 100_000)
AFTER_CAP, BEFORE_CAP, DROP_CAP = 1807, 1807, 500  # Separate hypotheses.
GRID = 2**60
PREFIX_CAP, INCOMING_QK = 500, F(1, 4_000_000)
HEADS = tuple((p, h) for _, p in SHAPES for h in (0, 1))


@dataclass(frozen=True)
class Transition:
    # Both operands of the hypothetical add have the same Q25 basis, degree,
    # component count and scale. No ciphertext product/relin/extra drop.
    before: tuple[int, int, int]  # towers, degree, components
    after: tuple[int, int, int]
    index: int
    big_scale: F
    dropped_prime: int
    output_scale: F
    divided_metadata_scale: F
    drift: F
    rounding: F
    digits: tuple[F, F]  # Q24, Q25 unscaled, after P-down


def _transition(public):
    parameters.check_profile(public)
    q = tuple(prime for prime, _ in public.q)
    p = tuple(prime for prime, _ in public.p)
    index = pow(5, HALF, 2 * N)
    digit_width = len(q) // 2
    P.require(p == routed.lift.P_BASIS and digit_width == 27 and index == 253953,
              "wrong half-repeat key or single-digit basis")
    digits = tuple(F(towers * 39 * N**2 * prod(q[:towers]), prod(p)) for towers in (24, 25))
    a24, big, drop = public.scale(24), public.big(25), q[24]
    divided = binary64(big / drop)
    P.require(abs(divided / a24 - 1) < F(1, 10**12), "V repack metadata drift exceeds source check")
    return Transition((25, 2, 2), (24, 1, 2), index, big, drop, a24, divided,
                      public.product_drift(25),
                      reciprocal._centered_alignment_sup(DROP_CAP) * base.D / a24, digits)


def _clear_append(rows, prefix):
    """Replay the pinned V lane=1, half=0 clear BSGS layout with tagged inputs."""
    P.require(type(rows) is type(prefix) is int and (rows, prefix) in SHAPES, "wrong V append shape")
    tags = np.arange(1, rows * FEATURES + 1).reshape(rows, FEATURES)
    source = np.zeros(PERIOD, dtype=np.int64)
    features = np.arange(FEATURES) * STRIDE
    source[features[:, None] + ROWS + np.arange(rows)] = tags.T
    lane = np.roll(source, -ROWS)
    babies = tuple(np.roll(lane, STRIDE - baby) for baby in range(ROWS))
    result = np.zeros_like(source)
    for giant in reversed(range((STRIDE + ROWS) // ROWS)):
        result = np.roll(result, -ROWS)
        for dest in range(STRIDE):
            token = (dest // ROWS + dest % ROWS) % len(ROUTES)
            if prefix - rows <= token < prefix:
                offset = STRIDE + token - (prefix - rows) - dest
                if offset // ROWS == giant:
                    at = features + dest + giant * ROWS
                    result[at] += babies[offset % ROWS][at]
    repeated = result + np.roll(result, -HALF)
    lo, hi = U._repack((tags, tags), rows, prefix, query=False, gain=1)
    P.require(not np.any(result[HALF:]) and np.all(lo <= repeated) and np.all(repeated <= hi)
              and np.array_equal(repeated, (lo + hi) / 2),
              "V lane, BSGS offsets or half-repeat differs from pinned layout")
    return repeated != 0


@cache
def _checked_layout(source):
    base._check_source(source)
    P.require("constexpr PackedBlock q54_block{2, 1, true, true, true};" in source
              and "constexpr uint32_t composed_ring = 131072;" in source
              and "RefreshProfile continuation_extra_tower_profile{FLEXIBLEAUTO, 60, 42, 2, 74};" in source
              and "case KeyStage::Repack: return {-32, 1, 4, 2048};" in source
              and U.TWO_DECODE_SHAPES == SHAPES and U.VALUE_TOWERS == 24
              and U.WIDTH == 128 and U.FEATURES == FEATURES
              and ORBIT == 16 * PERIOD and PERIOD == 2 * STRIDE * FEATURES,
              "wrong generated V shape or provider profile")
    staged, binding, skip = U._generated_composition_operands()
    candidate = U._checked_generated_candidate(staged, binding, skip)
    weights = np.frombuffer(candidate.output, "<f8").reshape(2, FEATURES, U.WIDTH)
    P.require(np.isfinite(weights).all() and np.max(abs(weights)) <= float(P.WEIGHT),
              "wrong generated per-head normalized O weight bound")
    live = np.zeros(PERIOD, dtype=np.bool_)
    coverage = []
    for (rows, prefix), phase in zip(SHAPES, candidate.phases, strict=True):
        program = phase[3]
        value = base._value_switches(program, U._delayed_value_schedule(program))[0]
        P.require(value.offsets == ROUTES and (value.towers, value.degree) == (24, 2),
                  "wrong generated forward value routes")
        _, causal = U._layout(rows, prefix)
        expected = tuple(tuple((d + row) % len(ROUTES) < prefix - rows + row + 1 and row < rows
                               for row in range(ROWS)) for d in range(len(ROUTES)))
        P.require(np.array_equal(causal, expected), "wrong causal lane layout")
        append = _clear_append(rows, prefix)
        P.require(not np.any(live & append), "V clear append overlaps earlier tokens")
        live |= append
        coverage.append(live.tobytes())
    return tuple(coverage)


@cache
def _roots():
    roots = routed.residual._slot_roots(N)
    exponents = tuple(2 * root + 1 for root in roots)
    # Positive rotation reads j+HALF; HYBRID bias is injected AT destination j,
    # after the signed negacyclic automorphism, at both conjugate embeddings.
    index = pow(5, HALF, 2 * N)
    P.require(all(exponents[(j + HALF) % ORBIT] == exponent * index % (2 * N)
                  for j, exponent in enumerate(exponents)) and
              len({min(e, 2 * N - e) for e in exponents}) == ORBIT, "wrong physical half-repeat orbit")
    return roots


@cache
def _bias_interval(r):
    # Tighter directed interval only to classify the analytic charge against
    # the slot diagnostic. Large r cannot be close to its crossing.
    lo_x = F(3141592653589793238 * r, 10**18 * 2 * N)
    hi_x = F(3141592653589793239 * r, 10**18 * 2 * N)
    if r <= 1024:
        return 10 / hi_x, 10 / (lo_x * (1 - hi_x**2 / 6))
    return F(10), F(10 * N, r)


def _diagnostic(transition, appends, active):
    """Bracket counts above the gate for the *modeled charge*, never noise."""
    low_count = high_count = padded_high = 0
    peak = tuple(appends * _charge(AFTER_CAP, bias, transition.digits[0], transition.output_scale)
                 for bias in _bias_interval(1))
    # The small-r bounds are monotone on [1,1024]. The large-r upper bound
    # is also monotone and safely below both the gate and the peak.
    large_upper = _charge(AFTER_CAP, _bias_interval(1025)[1],
                          transition.digits[0], transition.output_scale)
    P.require(appends * large_upper < min(GATE, peak[0]), "slot diagnostic needs a wider root interval")
    for j, root in enumerate(_roots()):
        r = min(2 * root + 1, 2 * N - 2 * root - 1)
        if r > 1024:
            continue
        bias_lo, bias_hi = _bias_interval(r)
        lo = appends * _charge(AFTER_CAP, bias_lo, transition.digits[0], transition.output_scale)
        hi = appends * _charge(AFTER_CAP, bias_hi, transition.digits[0], transition.output_scale)
        low_count += lo > GATE
        high_count += hi > GATE
        padded_high += hi > GATE and not active[j % PERIOD]
    return peak, (low_count, high_count), padded_high


def _charge(cap, bias, digit, denominator):
    # Unsigned lift = centered P/P + 10 times the all-ones polynomial.
    # P-down subtracts both lifts (B + A*s in decryption); only A multiplies
    # the secret. Upper-bound their magnitudes without assuming cancellation.
    return ((1 + base.S) * (cap + bias) + digit) / denominator


@cache
def _upper_points(cap, digit, denominator):
    # Existing directed 637/1000 small-root enclosure, integer ceiling.
    bias = tuple(routed._bias_radius(N, root) for root in _roots())
    rounded = {b: ceil(GRID * _charge(cap, b, digit, denominator)) for b in set(bias)}
    return tuple(rounded[b] for b in bias)


def _row_bounds(points, rows, prefix, *, causal=False):
    # Follow physical rotations across packed-replica boundaries before taking
    # any max. Projection uses public weight <=2^-14 after dividing fourfold O
    # by four. Both heads consume the same V; add their weights in absolute value.
    P.require(type(points) is tuple and len(points) == ORBIT and
              all(type(x) is int and 0 <= x <= (2**63 - 1) // FEATURES for x in points),
              "invalid directed full-orbit points")
    P.require(type(rows) is type(prefix) is int and (rows, prefix) in SHAPES and type(causal) is bool,
              "wrong row projection shape")
    indices = np.arange(ORBIT).reshape(-1, STRIDE)[:, :rows]
    point = np.asarray(points, dtype=np.int64)
    selected = [point[(indices + offset) % ORBIT] for offset in ROUTES]
    if causal:
        mask = U._layout(rows, prefix)[1]
        selected = [np.where(mask[d, :rows], values, 0) for d, values in enumerate(selected)]
    feature = np.maximum.reduce(selected)
    projected = sum(np.roll(feature, -step, axis=0) for step in range(FEATURES))
    # Squaring uses Python ints; the preceding sum was checked to fit int64.
    replicas = projected.reshape(ORBIT // PERIOD, U.WIDTH, rows)
    return tuple(2 * P.WEIGHT * F(routed.lift.ceil_sqrt(max(
        sum(int(x)**2 for x in block[:, row]) for block in replicas)), GRID) for row in range(rows))


@dataclass(frozen=True)
class AttentionMass:
    prefix: int
    head: int
    clear_lower: F  # Witness from a consumed row, in the unit-gain clear replay.
    upper: F


def _route_masses(weights):
    """Directed lower/upper sums of eight clear weight magnitudes (Q50)."""
    size = len(weights)
    P.require(ROUTES == window.ROUTES
              and len({h % size for h in ROUTES}) == len({h % ORBIT for h in ROUTES}) == 8
              and ORBIT % size == 0, "repeat attention routes alias")
    lower = tuple(max(lo, -hi, 0) for lo, hi in weights)
    upper = tuple(map(window._mag, weights))
    for j in range(size):
        indices = tuple((j + offset) % size for offset in ROUTES)
        yield sum(lower[k] for k in indices), sum(upper[k] for k in indices)


def _alignment_transport(public, source, target, routes):
    gain = 1 + public.alignment_drift(source, target, public.scalar(source, target))
    _, rounding = window._remainder_split("generic", public.scale(target))
    return gain, base._routed_l2(routes) * rounding


def _head_mass(clear, head, sensitivity, endpoints, public):
    # SSA103 = SSA101 * SSA102 in the unit-gain clear replay. Multiply their
    # bound directed endpoints; never reconstruct W using ideal softmax.
    left, right = (window._clear_fixed(endpoints[cut]) for cut in head.input_cuts[1:])
    weights = tuple(map(window._mul, left, right))
    inverse = window._clear_fixed(clear.suffix.x125)
    P.require(len(weights) == len(inverse) == PERIOD, "repeat attention clear coverage differs")

    # _sensitivity_head inflates SSA110 by the ALL-eight-route W disk, and
    # SSA125 by its polynomial response. inverse_radius adds the independent
    # reciprocal-window and evaluation errors on those inflated caps.
    perturbed = sensitivity.head
    weight_error = perturbed.reciprocal[110 - 104].clear - head.reciprocal[110 - 104].clear
    inverse_error = perturbed.caps[2] - head.caps[2] + sensitivity.inverse_radius
    w_gain, w_round = _alignment_transport(public, 27, 24, ROUTES)
    i_gain, i_round = _alignment_transport(public, 23, 22, (0,))
    coefficient = abs(clear.suffix.c137)
    # The coefficient on V[j+h] is W24[j+h] * I22[j] * 8 * c_encoded[j]
    # times the gains at the SSA133 delayed drop and the SSA137/138 drops.
    # Additive injections at these V-dependent sites are separate even when
    # they differ between the two V inputs.
    gain = prod(1 + public.product_drift(level) for level in (24, 23, 22))
    scalar = 8 * gain * (coefficient + base.E)
    upper = lower = F(0)
    for j, ((w_lo, w_hi), (i_lo, i_hi)) in enumerate(zip(_route_masses(weights), inverse, strict=True)):
        # Clear bytes repeat, but routed disks/rounding cover distinct roots
        # on every replica. No causal mask, even for clear zero routes.
        w_mass = w_gain * (F(w_hi, window.Q) + weight_error) + w_round
        i_abs = i_gain * (F(window._mag((i_lo, i_hi)), window.Q) + inverse_error) + i_round
        # Product of inflated magnitudes includes W*I cross terms, including
        # alignment rounding and scalar encoding error multiplying V error.
        upper = max(upper, scalar * w_mass * i_abs)
        if j % STRIDE < head.phase.active_rows:
            lower = max(lower, 8 * coefficient * F(w_lo * max(i_lo, -i_hi, 0), window.Q**2))
    return AttentionMass(head.phase.prefix, head.index, lower, upper)


def generated_attention_masses():
    """Bound SSA2 V-error transport to SSA138 under the integrated perturbation profile.

    Includes the specific generated SSA69/75/94 fixtures, not arbitrary
    centered remainders at those sites. Assumes centered arithmetic on the
    suffix. The wrap/row checks of integrated_sweep are separate.
    """
    replay, public, downstream = score._charged_suffix()
    expected_replay, reference = wrap._projection_reference()
    parameters.check_profile(public)
    P.require(public is parameters.public_profile() and base._same_replay_value(replay, expected_replay),
              "repeat attention replay or public profile differs")
    cases = tuple(zip(wrap._clear_replay(), prefix._clear_heads(), downstream, reference, strict=True))
    P.require(tuple((head.phase.prefix, head.index) for (head, _), _, _, _ in cases) == HEADS,
              "repeat attention phase/head order differs")
    for (head, suffix), source, (clear, projected, budget, radii), (_, _, expected_budget, expected_radii) in cases:
        wrap._bind_integrated_head(head, suffix, source, clear, projected)
        P.require(base._same_replay_value(budget, expected_budget)
                  and base._same_replay_value(radii, expected_radii), "repeat attention routed budgets differ")

    endpoints = dict(zip(base.source_cut_sites(replay), replay.source_endpoints, strict=True))
    noise = window.EarlyNoise(F(0), F(0), 500, None)
    q29_switch = window._q29_switch_l2(public, (27, 2))
    qk = prefix._bound(INCOMING_QK)
    masses = []
    for (head, _), source, (clear, projected, budget, radii), _ in cases:
        _, loose = wrap._run_prefix(head, (INCOMING_QK, INCOMING_QK), public, True)
        orbit = prefix._head_radius(source, PREFIX_CAP, True, qk, qk)
        e54, score_slots = score._physical_prefix_slots(clear, source, orbit, public)
        P.require(e54 <= loose[0] and F(max(slot.e68 for slot in score_slots), score.Q) <= loose[1],
                  "directed cuts exceed their checked prefix envelope")
        caps, early, slots = window._early_alignment_window(
            clear, public, (500, 500), noise=noise, routed82=radii, score_slots=score_slots)
        sensitivity = window._sensitivity_head(clear, projected, budget, caps, (500, 500, 500),
                                               public=public, q29_switch=q29_switch, early=early, slots=slots)
        masses.append(_head_mass(clear, projected, sensitivity, endpoints, public))
    return tuple(masses)


@dataclass(frozen=True)
class PhaseBound:
    prefix: int
    appends: int
    after_peak: tuple[F, F]   # Interval for modeled repeat-only charge.
    after_above_gate: tuple[int, int]
    after_padding_above_gate: int  # Count at the upper endpoint; padding = V clear zero.
    after_rows: tuple[F, ...]
    after_with_drop_rows: tuple[F, ...]
    before_switch_peak: F
    before_total_peak: F
    before_rows: tuple[F, ...]


def compare(*, attention_mass=1, before_centered_cap=BEFORE_CAP, repeated_clear_sup=1):
    """Diagnostic with a caller-supplied mass hypothesis (default: unit).

    Mass bounds sum(abs(effective weights)) per feature, row and head. The
    generated replay does not imply unit mass. The separate causal diagnostic
    also requires exact causal support in both heads.
    """
    mass = base._snapshot_radius(attention_mass, "expected exact nonnegative attention mass")
    transition, phases, unit_causal = _compare((mass,) * len(SHAPES), before_centered_cap, repeated_clear_sup)
    return transition, phases, mass * unit_causal


def _compare(masses, before_centered_cap, repeated_clear_sup):
    # None uses generic unsigned P lifts at Q25. repeated_clear_sup bounds
    # each ideal repeated append before drift, in normalized value units.
    clear = base._snapshot_radius(repeated_clear_sup, "expected exact nonnegative repeated clear sup")
    if before_centered_cap is not None:
        cap = base._snapshot_radius(before_centered_cap, "expected exact nonnegative Q25 centered cap")
        P.require(cap <= 10 * N, "Q25 centered cap exceeds generic coefficient envelope")
    coverage = _checked_layout(base._PROVIDER.read_text())
    transition = _transition(parameters.public_profile())
    after = _upper_points(AFTER_CAP, transition.digits[0], transition.output_scale)
    denominator = transition.dropped_prime * transition.output_scale
    before = (_charge(20 * N, 0, transition.digits[1], denominator) if before_centered_cap is None else
              _charge(cap, _bias_interval(1)[1], transition.digits[1], denominator))
    # Move the entire repeat before the existing sole drop: the new rotation
    # adds once at Q25, then has its coefficient error divided by q25. Charge
    # one centered drop on the new input, plus signed clear gain drift.
    drift = abs(transition.drift) * clear
    before_total = before + transition.rounding + drift
    # Under a separate C500 hypothesis on the current drop, its injected
    # error is carried down both legs of the later repeat. Clear gain drift
    # commutes with the ideal repeat and is charged once on repeated clear V.
    after_drop = 2 * transition.rounding + drift
    result = []
    for count, ((rows, prefix), active, mass) in enumerate(zip(SHAPES, coverage, masses, strict=True), 1):
        uniform_row_gain = mass * 2 * FEATURES * P.WEIGHT * P.ROW_NORM
        peak, above, padded = _diagnostic(transition, count, active)
        after_rows = tuple(count * mass * radius for radius in _row_bounds(after, rows, prefix))
        after_with_drop = tuple(row + count * after_drop * uniform_row_gain for row in after_rows)
        before_rows = (count * before_total * uniform_row_gain,) * rows
        result.append(PhaseBound(prefix, count, peak, above, padded, after_rows, after_with_drop,
                                 count * before, count * before_total, before_rows))
    causal_first = _row_bounds(after, *SHAPES[0], causal=True)[0]
    return transition, tuple(result), causal_first


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attention-mass", type=F, help="override with an explicitly hypothetical mass")
    parser.add_argument("--repeated-clear-sup", type=F, default=1)
    parser.add_argument("--generic-before", action="store_true")
    args = parser.parse_args()
    cap = None if args.generic_before else BEFORE_CAP
    if args.attention_mass is None:
        print(f"Generated mass: delayed Q43, Q=K={INCOMING_QK}, prefix C{PREFIX_CAP}, "
              f"Q36/Q32 C{score.CENTERED_CAP}, integrated downstream caps and SSA69/75/94 fixtures.", flush=True)
        heads = generated_attention_masses()
        for head in heads:
            print(f"  prefix {head.prefix}/head {head.head}: clear witness >= {head.clear_lower // P.STEP}e-12, "
                  f"perturbed mass <= {ceil(head.upper / P.STEP)}e-12")
        # Existing physical projection adds both heads; use their larger mass
        # for each phase, uniformly across all features/rows/replicas.
        masses = tuple(max(left.upper, right.upper) for left, right in zip(heads[::2], heads[1::2], strict=True))
    else:
        mass = base._snapshot_radius(args.attention_mass, "expected exact nonnegative attention mass")
        masses = (mass,) * len(SHAPES)
        print(f"Hypothetical attention mass <= {args.attention_mass}.")
    transition, phases, causal_first = _compare(masses, cap, args.repeated_clear_sup)
    print("Generated CPU-only V half-repeat +2048/index", transition.index,
          "| 65536 physical slots and conjugates; 16 replicas of 4096")
    print(f"After: repeat-only Q24/1 | B/A centered cap {AFTER_CAP} independently assumed")
    print("Before: Q25/2 equal-state add, one drop to Q24/1, two components throughout | "
          f"{'B/A centered cap ' + str(cap) if cap is not None else 'generic unsigned B/A'} | "
          f"drop C{DROP_CAP} assumed independently")
    print(f"Q25 big={transition.big_scale}, q25={transition.dropped_prime}, "
          f"A24={transition.output_scale}, divided metadata scale={transition.divided_metadata_scale}, "
          f"physical gain drift={transition.drift}")
    print(f"Unscaled digit charges Q24/Q25 (ceil 1e-50): "
          f"{[ceil(x * 10**50) for x in transition.digits]}; "
          f"per-drop C{DROP_CAP} charge {ceil(transition.rounding / P.STEP)} (ceil 1e-12)")
    print(f"Repeated clear sup <= {args.repeated_clear_sup}; "
          "all bounds below rounded up in 1e-12 units (except repeat peaks lower endpoints).")
    for phase in phases:
        lo, hi = (x / P.STEP for x in phase.after_peak)
        print(f"prefix {phase.prefix} ({phase.appends} appends): after slot peak [{lo // 1},{ceil(hi)}], "
              f">1e-5 count interval {phase.after_above_gate} including "
              f"{phase.after_padding_above_gate} upper candidates on zero clear V; "
              f"before switch peak (ceil 1e-18) {ceil(phase.before_switch_peak * 10**18)}, "
              f"before switch+drop+drift peak {ceil(phase.before_total_peak / P.STEP)}")
        print(f"  normalized row L2 increment, after repeat only "
              f"{[ceil(x / P.STEP) for x in phase.after_rows]}, after with separate C500 drop+drift "
              f"{[ceil(x / P.STEP) for x in phase.after_with_drop_rows]}, before switch+drop+drift "
              f"{[ceil(x / P.STEP) for x in phase.before_rows]}")
    print("Prefill row 0 diagnostic assumes unit mass and exact causal support in both heads; "
          f"normalized repeat-only row bound {ceil(causal_first / P.STEP)}.")
    print("Slot gate classifies the analytic charge, not noise. Rows transport only the named V terms "
          "through perturbed attention and clear normalized O; exclude additive suffix/projection noise, "
          "earlier V errors, live residue and end-to-end qualification.")
    print("Do not add these increments to integrated rows, which already charge total V.")


if __name__ == "__main__":
    main()
