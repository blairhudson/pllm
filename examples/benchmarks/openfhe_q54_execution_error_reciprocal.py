"""Conditional Q28 delayed-reciprocal experiment; no native selector or proof.

Keep SSA103 relinearized at degree two through SSA110; reduce the completed
window once to Q27, and reduce the retained SSA103 separately for SSA126.
Both drops divide by q28 and reset to a27. SSA126–138 keep the Q24 delayed
value route. Source and wire checked by openfhe_q54_execution_error.

Additional predicates: q25..q30 < 2^43, ordered active Q28 digits Q[0:27]
and Q[27:28] with the corresponding key limbs, same P, honest unreduced
HYBRID, nominal scales in the original window, and drift <=2e-12 for
a28^2/(q28*a27) and a30*h/(q29*a28). Here h is the actual rounded Q30→Q28
alignment scalar, positive and <2^43. This is an envelope over those
predicates; this experiment does not observe the extra primes, scales,
alignment, or key material in any execution. Q28 relin retains two
ciphertext components. Each window addition requires exactly equal
ordered Q28 bases, degree two, and scale a28²; each rotation must preserve
all three. Each branch resets independently to nominal a27 only after
its centered drop. Remaining alignment/product predicates are inherited
from the original Q24 delayed-value and Q27 reciprocal models.

Centered sensitivity is a separate hypothesis. For each head, let r_j
be the coefficientwise centered q29 residue of h times SSA101 component
j, divided by q29. On dropping q29 the normalized error is
-(r_0 + r_1*s)/a28; use ||r_0||_sup <= N/2, ||s||_sup <= 4096 and
assume ||r_1||_sup <= C over every odd root. Generated coefficient
fixtures exercise a directed evaluator only. No measured private limb,
key selection, or publication decision feeds this experiment.
"""

from collections import Counter
from dataclasses import dataclass, replace
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from math import cos, pi, prod
from random import Random
from struct import unpack_from
from threading import Lock
from time import perf_counter

from examples.benchmarks import openfhe_q54_execution_error as base
from examples.benchmarks import openfhe_q54_execution_error_parameters as parameters
from examples.benchmarks import openfhe_q54_lift_bound as directed
from examples.benchmarks.openfhe_q54_switch_oracle import _bit_reversed_odd


U = base.upstream
W_FORK = 139  # logical allocation event only; not a wire SSA
_PRIME_LIMIT = 2**43
_COEFF_SCALE_LIMIT = 2**86  # also covers a30*h before the Q30 alignment
_Q27_PRODUCT_LIMIT = prod(U._Q24_MODULI) * _PRIME_LIMIT**3
_DIGITS = (27, 1)
# Public test-only continuation of the known Q24 prefix, not the actual
# FLEXIBLEAUTO q25..q30, roots, scales or scalar encoder result.
_TEST_BASIS = (*U._Q24_MODULI, 4398044938241, 4398021869569, 4398021345281,
               4398018723841, 4398010859521, 4398007713793)
_TEST_ROOT = 1201710583264  # 7^((q29-1)/(2*N)) mod q29, order exactly 2*N


@dataclass(frozen=True)
class Allocation:
    event: int
    dependencies: tuple[int, ...]
    allocated: int
    resident: int
    chain_overlap: int = 0


@dataclass(frozen=True)
class Liveness:
    peak_towers: int
    peak_values: int
    window_towers: int
    fork_towers: int
    value_product_towers: int
    peak_with_chain_overlap: int


def _digit_noise(digits):
    base.prior.require(digits == _DIGITS, "Q28 must use both ordered HYBRID digits (27, 1)")
    # Each unsigned complement lift is a sum of n terms < Q_digit.
    # Multiplication by the key cancels the P-scaled gadget term modulo
    # Q28P20; P is removed once after accumulating both digit products.
    # Parseval and the coefficient convolution bound cost N² per digit.
    return tuple(F(n * 39 * base.N**2 * modulus, prod(base.P_BASIS))
                 for n, modulus in zip(digits, (_Q27_PRODUCT_LIMIT, _PRIME_LIMIT), strict=True))


def _switch_l2():
    return (sum(_digit_noise(_DIGITS)) + 20 * base.N * (1 + base.S)) / base.D**2


def _window_switches(head):
    # Verify the actual audited reciprocal dependencies and physical order,
    # then reuse the independently expanded, isomorphic Q24 value window.
    value_rotations = head.switches[1:8]
    expected = ((5, 103, 4), (0, 103, 104), (5, 105, 4), (5, 106, 4),
                (0, 105, 107), (5, 108, 16), (0, 108, 109))
    window = head.reciprocal[:7]
    base.prior.require(tuple((op.opcode, op.left, op.rhs) for op in window) == expected
                       and tuple(op.ssa for op in window) == tuple(range(104, 111)),
                       "reciprocal Q28 window dependency differs")
    physical = tuple(site for op in window for site in op.rotations)
    base.prior.require(tuple((s.site, s.substep, s.rotation) for s in physical) ==
                       tuple((s.site - 23, s.substep, s.rotation) for s in value_rotations),
                       "reciprocal Q28 physical switch order differs")
    return tuple(base.Switch(s.stage, s.site, s.substep, s.rotation, 28, 2, v.offsets)
                 for s, v in zip(physical, value_rotations, strict=True))


def _allocation_events(program, delayed):
    order = U._DELAYED_VALUE_ORDER
    U._check_delayed_value_order(program, order)
    records = U._audit_packed_wire(program, "Q28 reciprocal allocation")
    towers = {0: U.SCORE_TOWERS, 1: U.SCORE_TOWERS, 2: U.VALUE_TOWERS}
    for ssa in order:
        op, left, rhs = unpack_from("<HHH", records[ssa - 3])
        deps = (left, rhs) if op in (0, 1) else (left,)
        if delayed and ssa == 126:
            base.prior.require(deps == (103, 2), "retained W fork consumer differs")
            deps = (W_FORK, 2)
        raw = min(towers[i] for i in deps)
        drop = ((op in (1, 3) and ssa != 126 and not (delayed and ssa == 103))
                or ssa == 133 or (delayed and ssa == 110))
        resident = raw - drop
        if delayed and 103 <= ssa <= 110:
            base.prior.require((raw, resident) == (28, 27 if ssa == 110 else 28),
                               "Q28 allocation scale-degree path differs")
        towers[ssa] = resident
        # During a chained Rotate, old intermediate and next result may
        # coexist before assignment, in addition to the original SSA input.
        overlap = raw if op == 5 and len(U.ROTATION_CHAINS.get(rhs, (rhs,))) > 1 else 0
        yield Allocation(ssa, deps, raw, resident, overlap)
        if delayed and ssa == 110:
            # Count a separate full-width clone before division, with both
            # the original SSA103 and reduced reciprocal window still held.
            towers[W_FORK] = 27
            yield Allocation(W_FORK, (103,), 28, 27)
    base.prior.require(towers[138] == U.CONTEXT_TOWERS, "allocation terminal differs")


def _quote(events, sibling):
    uses = Counter(dep for event in events for dep in event.dependencies)
    uses.update((1, 2))  # both resident KV owners survive their last SSA use
    live = {0: U.SCORE_TOWERS, 1: U.SCORE_TOWERS, 2: U.VALUE_TOWERS}
    peak_towers, peak_values = sum(live.values()) + sibling, len(live) + 2
    peak_with_chain_overlap = peak_towers
    allocated = {}
    for event in events:
        base.prior.require(all(dep in live for dep in event.dependencies), "retired allocation dependency")
        allocated[event.event] = sum(live.values()) + sibling + event.allocated
        peak_towers = max(peak_towers, allocated[event.event])
        peak_with_chain_overlap = max(peak_with_chain_overlap, allocated[event.event] + event.chain_overlap)
        peak_values = max(peak_values, len(live) + 3)
        live[event.event] = event.resident
        for dep in event.dependencies:
            uses[dep] -= 1
            if not uses[dep]:
                del live[dep]
    base.prior.require(set(live) == {1, 2, 138}, "allocation retirement differs")
    return Liveness(peak_towers, peak_values, max(allocated[i] for i in range(103, 111)),
                    allocated.get(W_FORK, 0), allocated[126], peak_with_chain_overlap)


def _liveness(replay):
    quotes = []
    for program in replay.programs:
        early, late = (tuple(_allocation_events(program, delayed)) for delayed in (False, True))
        siblings = (U.SCORE_TOWERS, U.RESIDUAL_TOWERS)
        unchanged = tuple(_quote(early, sibling) for sibling in siblings)
        base.prior.require(tuple(q.peak_towers for q in unchanged) == (412, 389),
                           "unchanged Q24 allocation reference differs")
        changed = tuple(_quote(late, sibling) for sibling in siblings)
        base.prior.require(all(q.peak_with_chain_overlap <= U._ATTENTION_LIVE_TOWERS
                               and q.peak_values + 1 <= U._LIVE_VALUES for q in changed),
                           "Q28 logical ciphertext allocation exceeds reference caps")
        quotes.append((unchanged, changed))
    return tuple(quotes)


def _centered(extent):
    # Use the verified prefix as a LOWER bound on Q28, Q27 and Q30.
    # The inverse embedding bounds each coefficient by root sup.
    q_floor = prod(U._Q24_MODULI)
    base.prior.require(2 * _COEFF_SCALE_LIMIT * extent < q_floor, "Q28 centered-wrap budget exceeded")


def _head_radii(head, left_radius, right_radius, delayed, alignment_l2, alignment_sup=0):
    left, right = head.weight_inputs
    # Q30 -> Q28: nominal scalar correction, discard Q30 limb, centered
    # divide by q29. Only the generic rounding model supplies routed L2.
    align_sup = (1 + base.DRIFT) * left_radius + base.DRIFT * left + alignment_sup
    rounding = alignment_l2
    product_sup = base._product(left, align_sup, right, right_radius)
    product_l2 = (right + right_radius) * rounding + _switch_l2()
    w = head.caps[1]
    _centered(max(left + align_sup + rounding, right + right_radius, w + product_sup + product_l2))
    # Both arms charge SSA103 relinearization at Q28, then the W used at
    # SSA126 gets an independent centered Q28 -> Q27 rescale in either arm.
    w_radius = base._rescale(w, product_sup + product_l2)
    if not delayed:
        switch_sup = base._routed_l2((0,)) * base._switch_l2(27, 1)
        return w_radius, base._reciprocal_radius(head, w_radius, switch_sup)

    switches = _window_switches(head)
    product_offsets = head.switches[0].offsets
    window_radius = (len(product_offsets) * product_sup + base._routed_l2(product_offsets) * product_l2
                     + sum(base._routed_l2(site.offsets) * _switch_l2() for site in switches))
    # Partial windows cannot have more than eight W terms. Use the summed
    # per-site bounds for all intermediate routes, including the four +4s.
    _centered(8 * (w + product_sup + product_l2 + len(switches) * _switch_l2()))
    clear_window = head.reciprocal[110 - 104].clear
    window_radius = base._rescale(clear_window, window_radius)
    _centered(max(w + w_radius, clear_window + window_radius))
    return w_radius, base._reciprocal_radius(head, w_radius, 0, window_radius=window_radius)


def _rows(replay, input_radii, delayed, alignment_l2, alignment_sup=0):
    radii = {}
    for head in replay.heads:
        v_cut, left_cut, right_cut = head.input_cuts
        radii[head.phase, None, 2, v_cut.digest] = input_radii[v_cut]
        w, i = _head_radii(head, input_radii[left_cut], input_radii[right_cut],
                           delayed, alignment_l2, alignment_sup)
        radii[head.phase, head.index, 103, head.cut_digests[1]] = w
        radii[head.phase, head.index, 125, head.cut_digests[2]] = i
    return base._conditional_rows(replay, radii)


def _input_radii(replay, common, entries):
    common = base._snapshot_radius(common, "expected exact nonnegative input radius")
    if entries is None:
        return dict.fromkeys(base.source_cut_sites(replay), common)
    base.prior.require(common == 0, "cannot combine common and explicit input radii")
    return base._bind_input_radii(replay, entries)


def conditional_rows(replay, input_radius=0, *, delayed=True, alignment_l2=None, input_radii=None):
    """Assume exact complex sup radii at V/Q24, SSA101/Q30 and SSA102/Q28.

    Supply a common radius or all 15 (InputCut, radius) pairs from the replay.
    An optional tighter SSA101 rounding radius is a what-if, never evidence.
    """
    replay = base._trusted_replay(replay)
    base.prior.require(type(delayed) is bool, "expected explicit arm")
    if alignment_l2 is None:
        alignment_l2 = base._round_l2()
    message = "expected exact SSA101 alignment L2 within generic bound"
    alignment_l2 = base._snapshot_radius(alignment_l2, message)
    base.prior.require(alignment_l2 <= base._round_l2(), message)
    return _rows(replay, _input_radii(replay, input_radius, input_radii), delayed, alignment_l2)


def _checked_centered_cap(cap):
    message = "expected exact centered component-one root cap in [0,N/2]"
    cap = base._snapshot_radius(cap, message)
    base.prior.require(cap <= F(base.N, 2), message)
    return cap


def _centered_alignment_sup(cap):
    cap = _checked_centered_cap(cap)
    # c0's normalized centered remainder costs N/2 in sup. For c1 use
    # the hypothesized all-root cap C and the unchanged matching secret.
    return (F(base.N, 2) + base.S * cap) / base.D


def centered_sensitivity_rows(replay, cap, input_radius=0, *, input_radii=None):
    """Assume C on all six heads and input radii as in conditional_rows."""
    generated = base._trusted_replay(replay)
    alignment_sup = _centered_alignment_sup(cap)
    # Propagate once on retained W and eight times on the SSA110 window.
    # No sqrt(8) for a sup input; relinearization/rotation still use L2.
    return _rows(generated, _input_radii(generated, input_radius, input_radii), True, 0, alignment_sup)


@lru_cache(maxsize=1)
def _directed_plan(size):
    # The reused plan budgets initial complex error of two Q50 units
    # and exact partial sums up to width (we need only width/2).
    # Half-angle intervals enclose each twiddle, and ambiguous Q50 floors
    # raise. If previous complex error is E<1 in real units, the next
    # costs <=2E + 2*(width+1) +2 in Q50 units: exact twiddle has norm 1,
    # complex twiddle quantization <2/S, and two coordinate floors cost <2/S.
    return directed.transform_plan(size, tower_count=2)


def _centered_remainder_bounds(limb, q29, h, size):
    base.prior.require(type(q29) is int and 2 < q29 < _PRIME_LIMIT and q29 % 2 == 1
                       and type(h) is int and 0 < h < _PRIME_LIMIT and len(limb) == size,
                       "invalid q29 alignment metadata or limb extent")
    base.prior.require(all(type(word) is int and 0 <= word < q29 for word in limb),
                       "noncanonical q29 coefficient residue")
    # Input is a coefficient-domain component-one limb before its drop.
    # For the alignment arm, removing q30 does not change the retained q29
    # residue, and h must be applied before centering.
    scale = directed.S
    fixed = []
    for word in limb:
        residue = h * word % q29
        centered = residue if 2 * residue < q29 else residue - q29
        fixed.append(centered * scale // q29)
    order, stages, error = _directed_plan(size)
    real, imag = directed.transform(fixed, order, stages)
    square = max(r * r + i * i for r, i in zip(real, imag, strict=True))
    # Euclidean complex error is bounded by the plan's recurrence.
    # isqrt/ceil_sqrt in magnitude_bounds round the norm outward.
    lower, upper = directed.magnitude_bounds(square, error)
    return F(lower, scale), F(upper, scale)


@dataclass(frozen=True)
class _RemainderProfile:
    size: int
    basis: tuple[int, ...]
    root: int
    a30: int
    a28: int
    a27: int
    real_big29: int
    h: int


@dataclass(frozen=True)
class _PinnedRemainderProfile:
    public: parameters.PublicProfile
    size: int
    h: int

    @property
    def basis(self):
        return tuple(q for q, _ in self.public.q[:30])

    @property
    def root(self):
        q, root = self.public.q[28]
        return pow(root, base.N // self.size, q)


def _pinned_remainder_profile(size):
    public = parameters.public_profile()
    return _PinnedRemainderProfile(public, size, public.scalar(30, 28))


def _remainder_profile(size):
    q28, q29 = _TEST_BASIS[27:29]
    root = pow(_TEST_ROOT, base.N // size, q29)
    # Exercise nearest-positive integer rounding with a nonintegral
    # RealBig29/a30. The chosen nominal scales give both gains exactly one.
    return _RemainderProfile(size, _TEST_BASIS, root, q29, q28, q28, q29 * q28 + q29 // 4, q28)


def _check_remainder_profile(profile):
    q28, q29 = profile.basis[27:29]
    base.prior.require(len(profile.basis) == 30 and len(set(profile.basis)) == 30
                       and all(q % (2 * profile.size) == 1 for q in profile.basis)
                        and all(q < _PRIME_LIMIT for q in profile.basis[24:])
                        and 0 < profile.root < q29 and pow(profile.root, profile.size, q29) == q29 - 1,
                        "generated q29 ordered basis or primitive root differs")
    if type(profile) is _PinnedRemainderProfile:
        parameters.check_profile(profile.public)
        profile.public.alignment_drift(30, 28, profile.h)
        profile.public.product_drift(28)
        return
    # Pocklington with known factor 2**21 of q29-1 (> sqrt(q29)).
    # 7**((q29-1)/2) == -1 makes the gcd witness valid for this odd q29.
    factor = 2**21
    base.prior.require((q29 - 1) % factor == 0 and factor**2 > q29
                       and pow(7, (q29 - 1) // 2, q29) == q29 - 1,
                       "generated q29 primality witness differs")
    a30, a28, a27 = profile.a30, profile.a28, profile.a27
    base.prior.require(all(base.D <= a <= 2**42 * F(10001, 10000) for a in (a30, a28, a27))
                       and 0 < profile.h < _PRIME_LIMIT
                       and profile.h == (2 * profile.real_big29 + a30) // (2 * a30)
                       and abs(F(a30 * profile.h, q29 * a28) - 1) <= base.DRIFT
                       and abs(F(a28**2, q28 * a27) - 1) <= base.DRIFT,
                       "generated q29 scale or rounded alignment scalar differs")


def _inverse_odd_ntt(words, q, root):
    """Invert bit-reversed odd-root words using an exact radix-2 transform."""
    size = len(words)
    output = list(words)
    inverse_root = pow(root, -1, q)
    width = 1
    while width < size:
        step = pow(inverse_root, size // width, q)
        twiddle = 1
        for offset in range(width):
            for left in range(offset, size, 2 * width):
                right = left + width
                a, b = output[left], output[right] * twiddle % q
                output[left], output[right] = (a + b) % q, (a - b) % q
            twiddle = twiddle * step % q
        width *= 2
    # Undo the negacyclic twist and divide by N, folded into one multiplier.
    factor = pow(size, -1, q)
    for index, word in enumerate(output):
        output[index] = word * factor % q
        factor = factor * inverse_root % q
    return output


@dataclass(frozen=True)
class _RemainderSite:
    cut: base.InputCut
    profile: _RemainderProfile | _PinnedRemainderProfile
    level: int = 24
    consumer: int = 103
    component: int = 1
    limb: int = 28
    degree: int = 1
    layout: str = "bit-reversed-odd-evaluation"
    operation: str = "alignment"
    output_towers: int = 28
    alignment_scalar: int | None = None

    @property
    def modulus(self):
        if type(self.profile) is _RemainderProfile:
            return self.profile.basis[self.limb]
        return self.profile.public.q[self.limb][0]

    @property
    def transform_root(self):
        if type(self.profile) is _RemainderProfile:
            return self.profile.root
        root = self.profile.public.q[self.limb][1]
        return pow(root, base.N // self.profile.size, self.modulus)

    @property
    def multiplier(self):
        if self.degree != 1:
            return 1
        return self.profile.h if self.alignment_scalar is None else self.alignment_scalar


@dataclass(frozen=True)
class _RemainderSample:
    site: _RemainderSite
    epoch: object
    owner: object
    words: tuple[int, ...]


def _fixture_terms(cut, profile):
    q = profile.basis[28]
    # Known centered post-h terms, spread across three monomials; the signs
    # exercise unsigned-to-centered conversion. The constant distinguishes cuts.
    return ((0, cut.phase.prefix * (q // 100) + cut.head),
            (profile.size // 16, -(q // 50)),
            (3 * profile.size // 16, q // 70))


@lru_cache(maxsize=2)
def _fixture_order(size):
    return tuple(odd % 32 for odd in _bit_reversed_odd(size))


def _fixture_words(site):
    profile = site.profile
    q, root = profile.basis[28], profile.root
    undo_h = pow(profile.h, -1, q)
    terms = tuple((index, coefficient * undo_h % q) for index, coefficient in _fixture_terms(site.cut, profile))
    points = tuple(sum(c * pow(root, index * odd, q) for index, c in terms) % q for odd in range(32))
    return tuple(points[odd] for odd in _fixture_order(profile.size))


_REMAINDER_OPERATIONS = ("plaintext product", "post-relinearization", "alignment")
_LATE_SITE_SCHEDULE = (101, 102, 103)
_EARLY_ALIGNMENTS = ((73, 75, 34, 33), (85, 89, 32, 31))
_FIVE_SITE_SCHEDULE = tuple(consumer for _, consumer, _, _ in _EARLY_ALIGNMENTS) + _LATE_SITE_SCHEDULE
_SIX_SITE_SCHEDULE = (73,) + _FIVE_SITE_SCHEDULE
_SSA73_PRODUCT = "SSA73 plaintext product"


def _early_sites(head, profile, program, schedule):
    base.prior.require(sha256(program).hexdigest() == head.phase.program, "wrong early alignment program owner")
    records = U._audit_packed_wire(program, "early alignment remainder")
    events = {event.event: event for event in _allocation_events(program, True)}
    for source, consumer, towers, target in _EARLY_ALIGNMENTS:
        source_record = records[source - 3]
        source_op = unpack_from("<HHH", source_record)
        product, lhs, rhs = unpack_from("<HHH", records[consumer - 3])
        expected_op, expected_rhs = ((3, 72, 0), 74) if source == 73 else ((2, 84, 0), 88)
        base.prior.require(source_op == expected_op and (product, lhs, rhs) == (1, source, expected_rhs)
                           and events[source].resident == towers and events[rhs].resident == target
                           and events[consumer].allocated == target and events[consumer].resident == target - 1,
                           "wrong early alignment graph or towers")
        # This digest identifies the generated source record within the
        # checked phase program, not a commitment to native limb words.
        cut = base.InputCut(head.phase, head.index, source, towers, sha256(source_record).hexdigest())
        if source in schedule:
            raw = events[source].allocated
            base.prior.require(raw == towers + 1 and profile.public.q[towers][0] == 4398096580609,
                               "wrong pinned SSA73 product basis")
            yield _RemainderSite(cut, profile, level=parameters.TOP - raw, consumer=source, limb=towers,
                                 degree=2, operation=_SSA73_PRODUCT, output_towers=towers)
        yield _RemainderSite(cut, profile, level=parameters.TOP - towers, consumer=consumer, limb=target,
                             operation=f"SSA{consumer} alignment", output_towers=target,
                             alignment_scalar=profile.public.scalar(towers, target))


def _centered_wave(modulus, size):
    return [round(modulus * cos(pi * i / size) / 100) for i in range(size)]


def _early_coefficients(site, ordinal, concentrated):
    size, q = site.profile.size, site.modulus
    if ordinal == 0 and concentrated == site.operation:
        inverse = pow(site.multiplier, -1, q)
        return [word * inverse % q for word in _centered_wave(q, size)]
    rng = Random(54 + 6 * site.consumer + ordinal)
    return [rng.randrange(q) for _ in range(size)]


def _drop_coefficients(backing, divisor, retained):
    return ([word % divisor for word in backing],
            [(word + divisor // 2) // divisor % retained for word in backing])


def _early_block_coefficients(sites, ordinal, concentrated):
    if not sites or sites[0].consumer != 73:
        return tuple(_early_coefficients(site, ordinal, concentrated) for site in sites)
    product, alignment, other = sites
    # Keep the existing pre-h SSA75 fixture Y. A separate centered q35
    # remainder defines its synthetic backing X before the SSA73 drop.
    y = _early_coefficients(alignment, ordinal, concentrated)
    q35 = product.modulus
    if ordinal == 0 and concentrated == product.operation:
        remainder = _centered_wave(q35, product.profile.size)
    else:
        rng = Random(54 + 6 * product.consumer + ordinal)
        remainder = [rng.randrange(q35) - q35 // 2 for _ in y]
    backing = [q35 * retained + r for retained, r in zip(y, remainder, strict=True)]
    dropped, retained = _drop_coefficients(backing, q35, alignment.modulus)
    return dropped, retained, _early_coefficients(other, ordinal, concentrated)


def _three_sites(left, right, profile):
    return (
        _RemainderSite(left, profile, level=23, consumer=101, limb=30, degree=2,
                       operation=_REMAINDER_OPERATIONS[0], output_towers=30),
        _RemainderSite(right, profile, level=25, consumer=102, limb=28, degree=2,
                       operation=_REMAINDER_OPERATIONS[1]),
        _RemainderSite(left, profile),
    )


def _odd_ntt(coefficients, q, root):
    """Forward negacyclic transform; DIF outputs bit-reversed evaluation."""
    result = []
    twist = 1
    for value in coefficients:
        result.append(value * twist % q)
        twist = twist * root % q
    width = len(result) // 2
    while width:
        step = pow(root, len(result) // width, q)
        twiddle = 1
        for offset in range(width):
            for left in range(offset, len(result), 2 * width):
                right = left + width
                a, b = result[left], result[right]
                result[left], result[right] = (a + b) % q, (a - b) * twiddle % q
            twiddle = twiddle * step % q
        width //= 2
    return tuple(result)


def _three_coefficients(sites, ordinal, concentrated):
    first, second, alignment = sites
    size = first.profile.size
    q31, q29, h = first.modulus, second.modulus, alignment.multiplier
    rng = Random(54 + ordinal)
    x = [rng.randrange(q31 * q29) for _ in range(size)]
    y = [rng.randrange(q29) for _ in range(size)]
    if concentrated in _REMAINDER_OPERATIONS and ordinal == 0:
        modulus = q31 if concentrated == first.operation else q29
        wave = _centered_wave(modulus, size)
        if concentrated == first.operation:
            x = [((word + q31 // 2) // q31 * q31 + r) % (q31 * q29)
                 for word, r in zip(x, wave, strict=True)]
        elif concentrated == second.operation:
            y = [word % q29 for word in wave]
        else:
            inverse = pow(h, -1, q29)
            x = [(r * inverse % q29) * q31 + word % q31 - q31 * (word % q31 > q31 // 2)
                 for word, r in zip(x, wave, strict=True)]
    # The retained opening is from the same generated backing X, rounded
    # after dropping q31; no fresh q29 draw for the alignment opening.
    dropped, retained = _drop_coefficients(x, q31, q29)
    return dropped, y, retained


@dataclass(frozen=True)
class LocalRemainderBound:
    prefix: int
    head: int
    operation: str
    root_upper: F
    rounding_sup: F
    gain_drift: F


class SyntheticRemainderCheck:
    """One-use six-head sequence with generated owner and epoch identities.

    The legacy arms return an aggregate cap and conditional rows. The pinned
    ordered-site schedules return local bounds only, with no row or no-wrap claim.
    """

    _OBSERVING = object()

    def __init__(self, replay, maximum, *, size=base.N, pinned=False, three_site=False,
                 site_schedule=None, concentrated=None):
        if hasattr(self, "_lock"):
            raise TypeError("cannot reinitialize a synthetic q29 sequence")
        if type(pinned) is not bool:
            raise TypeError("pinned must be a bool")
        if type(three_site) is not bool:
            raise TypeError("three_site must be a bool")
        if site_schedule is not None and (type(site_schedule) is not tuple
                                          or any(type(site) is not int for site in site_schedule)):
            raise TypeError("site_schedule must be a tuple of exact ints or None")
        if concentrated is not None and type(concentrated) is not str:
            raise TypeError("concentrated must be a str or None")
        self._lock = Lock()
        self._replay = base._trusted_replay(replay)
        self._maximum = _checked_centered_cap(maximum)
        base.prior.require(type(size) is int and 16 <= size <= base.N and size & (size - 1) == 0,
                           "invalid generated q29 ring size")
        base.prior.require(not three_site or pinned, "three-site sequence requires pinned public parameters")
        base.prior.require(site_schedule is None or (pinned and not three_site
                           and site_schedule in (_LATE_SITE_SCHEDULE, _FIVE_SITE_SCHEDULE, _SIX_SITE_SCHEDULE)),
                           "invalid pinned remainder site schedule")
        self._schedule = _LATE_SITE_SCHEDULE if three_site else site_schedule
        profile = _pinned_remainder_profile(size) if pinned else _remainder_profile(size)
        _check_remainder_profile(profile)
        cuts = tuple(head.input_cuts[1] for head in self._replay.heads)
        base.prior.require(tuple((cut.phase.prefix, cut.head, cut.ssa, cut.towers) for cut in cuts)
                           == tuple((p, h, 101, 30) for p in (4, 5, 6) for h in (0, 1)),
                           "generated SSA101 coverage differs")
        self._concentrated = concentrated
        if self._schedule:
            programs = dict(zip((head.phase for head in self._replay.heads[::2]), self._replay.programs, strict=True))
            sites = []
            for head in self._replay.heads:
                late = _three_sites(*head.input_cuts[1:], profile)
                early = (tuple(_early_sites(head, profile, programs[head.phase], self._schedule))
                         if self._schedule != _LATE_SITE_SCHEDULE else ())
                block = early + late
                base.prior.require(tuple(site.consumer for site in block) == self._schedule and
                                   late[0].modulus == 4398120173569, "wrong pinned remainder site order or q31")
                sites.extend(block)
            self._sites = tuple(sites)
            for site in self._sites:
                q, root = site.modulus, site.transform_root
                base.prior.require(pow(root, size, q) == q - 1, "wrong pinned site primitive root")
            self._site_caps = []
            self._issued_words = {}
        else:
            self._sites = tuple(_RemainderSite(cut, profile) for cut in cuts)
        base.prior.require(concentrated is None or (self._schedule and
                           any(site.operation == concentrated for site in self._sites)),
                           "unknown concentrated remainder site")
        self._epoch = object()
        owners = {}
        self._owners = tuple(owners.setdefault((site.cut.phase.prefix, site.cut.head, site.cut.ssa), object())
                             for site in self._sites)
        self._issued = False
        self._next = 0
        self._cap = F(0)

    def __copy__(self):
        raise TypeError("cannot copy a synthetic q29 sequence")

    def __deepcopy__(self, memo):
        raise TypeError("cannot deepcopy a synthetic q29 sequence")

    def __reduce__(self):
        raise TypeError("cannot pickle a synthetic q29 sequence")

    def __reduce_ex__(self, protocol):
        raise TypeError("cannot pickle a synthetic q29 sequence")

    def samples(self):
        with self._lock:
            base.prior.require(not self._issued and self._next == 0, "synthetic q29 samples already issued or spent")
            self._issued = True
        if self._schedule:
            return self._ordered_samples()
        return (self._sample(i, _fixture_words(site)) for i, site in enumerate(self._sites))

    def _ordered_samples(self):
        width = len(self._schedule)
        for ordinal, start in enumerate(range(0, len(self._sites), width)):
            sites = self._sites[start:start + width]
            early, late = sites[:-3], sites[-3:]
            coefficients = (*_early_block_coefficients(early, ordinal, self._concentrated),
                            *_three_coefficients(late, ordinal, self._concentrated))
            for index, (site, values) in enumerate(zip(sites, coefficients, strict=True), start):
                words = _odd_ntt(values, site.modulus, site.transform_root)
                with self._lock:
                    base.prior.require(self._next is not None, "spent synthetic q29 sequence")
                    self._issued_words[index] = words
                yield self._sample(index, words)

    def _sample(self, index, words):
        site = self._sites[index]
        cut = replace(site.cut, phase=replace(site.cut.phase))
        public = replace(site, cut=cut, profile=replace(site.profile))
        return _RemainderSample(public, self._epoch, self._owners[index], words)

    def observe(self, sample):
        with self._lock:
            index, self._next = self._next, None
            base.prior.require(self._issued and type(index) is int and index < len(self._sites),
                               "spent or unissued synthetic q29 sequence")
            self._next = self._OBSERVING
        try:
            upper = self._observe_bound(sample, index)
        except BaseException:
            with self._lock:
                self._next = None
            raise
        with self._lock:
            # An overlapping observe or finish burns the in-flight sequence.
            base.prior.require(self._next is self._OBSERVING, "spent synthetic q29 sequence during observation")
            self._cap = max(self._cap, upper)
            if self._schedule:
                self._site_caps.append(upper)
            self._next = index + 1

    def _observe_bound(self, sample, index):
        site = self._sites[index]
        base.prior.require(type(sample) is _RemainderSample and sample.epoch is self._epoch
                           and sample.owner is self._owners[index] and base._same_replay_value(sample.site, site),
                           "synthetic q29 owner, epoch, order or metadata differs")
        q = site.modulus
        words = sample.words
        if self._schedule:
            with self._lock:
                expected = self._issued_words.pop(index, None)
        else:
            expected = _fixture_words(site)
        base.prior.require(type(words) is tuple and len(words) == site.profile.size
                           and all(type(word) is int and 0 <= word < q for word in words)
                            and words == expected, "synthetic q29 evaluation words differ")
        limb = _inverse_odd_ntt(words, q, site.transform_root)
        lower, upper = _centered_remainder_bounds(limb, q, site.multiplier, site.profile.size)
        verdict = directed.classify(lower, upper, self._maximum)
        base.prior.require(verdict == "fit", f"synthetic directed q29 cap: {verdict}")
        return _checked_centered_cap(upper)

    def finish(self):
        with self._lock:
            index, self._next = self._next, None
            base.prior.require(index == len(self._sites), "incomplete or spent synthetic q29 sequence")
            cap = _checked_centered_cap(self._cap)
        if self._schedule:
            return tuple(self._local_bound(site, upper)
                         for site, upper in zip(self._sites, self._site_caps, strict=True))
        alignment_sup = _centered_alignment_sup(cap)
        rows = _rows(self._replay, _input_radii(self._replay, 0, None), True, 0, alignment_sup)
        return cap, rows

    @staticmethod
    def _local_bound(site, upper):
        public = site.profile.public
        target = site.output_towers
        drift = (public.alignment_drift(site.cut.towers, target, site.multiplier) if site.degree == 1
                 else public.product_drift(target + 1))
        upper = _checked_centered_cap(upper)
        # Term on the complex embedding of c0 + c1*s, conditional on |s|
        # <= 4096. The signed gain residual is separate from rounding.
        rounding = (F(site.profile.size, 2) + base.S * upper) / public.scale(target)
        return LocalRemainderBound(site.cut.phase.prefix, site.cut.head, site.operation, upper, rounding, drift)


def main():
    sample = base.generated_replay()
    replay = base._trusted_replay(sample)
    print("Conditional CPU model, generated 4/1/1; live refusal.")
    print("Generated source cuts (shared resident V + per-head SSA101/102):", len(base.source_cut_sites(replay)))
    print("Q28 unscaled key-noise L2 by digit (ceil in 1e-12):",
          list(map(base._ceil_units, _digit_noise(_DIGITS))))
    print("Q28 degree-two / unchanged Q24 degree-two switch L2 (ceil in 1e-18):",
          *(-(-bound // F(1, 10**18)) for bound in (_switch_l2(), base._switch_l2(24, 2))))
    for prefix, (early, delayed) in zip((4, 5, 6), _liveness(replay), strict=True):
        print(f"Prefix {prefix} liveness (unchanged then Q28; heads 0/1):", early, delayed)
    print(f"Reference logical caps: {U._ATTENTION_LIVE_TOWERS} towers / {U._LIVE_VALUES} values; "
          "ciphertext counts exclude internal HYBRID, alignment, and allocator scratch.")
    rounding = base._round_l2()
    exact_inputs = _input_radii(replay, 0, None)
    arms = (
        ("Original Q24 exact V/W/I", base._conditional_rows(replay, dict.fromkeys(base.cut_sites(replay), 0))),
        ("Original Q27 switch discriminator", base.reciprocal_rows(sample, base._routed_l2((0,)) *
                                                                  base._switch_l2(27, 1))),
        ("Matched early Q27", _rows(replay, exact_inputs, False, rounding)),
        ("Delayed Q28", _rows(replay, exact_inputs, True, rounding)),
        ("Delayed Q28 with exact SSA101 alignment rounding", _rows(replay, exact_inputs, True, 0)),
    )
    for name, rows in arms:
        print(f"{name} row bounds (ceil in 1e-12):", list(map(base._ceil_units, rows)))
    target = U.UPSTREAM_L2
    if max(arms[3][1]) > target:
        print("Generic delayed Q28 misses target even with exact V/SSA101/SSA102.")

    def alignment_cost(radius):
        return max(_rows(replay, exact_inputs, True, radius))

    if alignment_cost(0) <= target < alignment_cost(rounding):
        cap = base.prior.floor_cap(alignment_cost, base.UNIT, base._ceil_units(rounding), target=target)
        print("Isolated SSA101 alignment L2 ceiling (floor in 1e-12), generic (ceil):",
              cap, base._ceil_units(rounding))
    cap = base.prior.floor_cap(lambda radius: max(_rows(replay, _input_radii(replay, radius, None), True, 0)), base.UNIT,
                               10**9, target=target)
    print("Common V/SSA101/SSA102 cap with exact SSA101 rounding (floor in 1e-12):", cap)
    public = parameters.public_profile()
    h = public.scalar(30, 28)
    print("Pinned public q29, root, h:", *public.q[28], h)
    print("Separate signed scale drift, SSA101 alignment / Q28 product:",
          float(public.alignment_drift(30, 28, h)), float(public.product_drift(28)))
    print("Remainder rows retain the generic scale envelope and separate 2e-12 drift charges.")
    for pinned in (False, True):
        start = perf_counter()
        synthetic = SyntheticRemainderCheck(sample, 500, pinned=pinned)
        for cut in synthetic.samples():
            synthetic.observe(cut)
        synth_cap, synth_rows = synthetic.finish()
        arm = "Pinned public parameters / synthetic words" if pinned else "Synthetic q29"
        print(f"{arm}: six ordered cuts fit; {6 * base.N} evaluation words; {perf_counter() - start:.2f}s.")
        print("Synthetic only: aggregate q29 root upper / worst exact-cut conditional row (ceil in 1e-12):",
              base._ceil_units(synth_cap), base._ceil_units(max(synth_rows)))
    start = perf_counter()
    pinned = SyntheticRemainderCheck(sample, 500, pinned=True, site_schedule=_SIX_SITE_SCHEDULE)
    for cut in pinned.samples():
        pinned.observe(cut)
    local_bounds = pinned.finish()
    print(f"Pinned six-site dense fixtures: {len(local_bounds)} local fits; {perf_counter() - start:.2f}s.")
    print("SSA73 contributes one local drop charge before SSA75, with product drift separate; "
          "c73 encoding is outside this checker.")
    print("SSA73/75 and SSA101/103 share retained coefficients by fixture construction. "
          "These checks do not establish window parity, a row bound, or live residue linkage.")
    for operation in dict.fromkeys(item.operation for item in local_bounds):
        bounds = [item for item in local_bounds if item.operation == operation]
        print(operation, "max root upper, max rounding sup (ceil in 1e-12), signed drift:",
              base._ceil_units(max(item.root_upper for item in bounds)),
              base._ceil_units(max(item.rounding_sup for item in bounds)), float(bounds[0].gain_drift))
    concentrated = SyntheticRemainderCheck(sample, 500, pinned=True, three_site=True,
                                           concentrated=_REMAINDER_OPERATIONS[0])
    try:
        concentrated.observe(next(concentrated.samples()))
    except ValueError as error:
        if str(error) != "synthetic directed q29 cap: definite rejection":
            raise
        print("Pinned three-site concentrated control: definite rejection at C=500.")
    else:
        raise AssertionError("concentrated synthetic remainder unexpectedly fit")
    for cap in (2148, 2149):
        rows = centered_sensitivity_rows(sample, cap)
        print(f"Centered remainder sensitivity, C={cap}, exact cuts (ceil in 1e-12):",
              list(map(base._ceil_units, rows)))
    cap = base.prior.floor_cap(lambda radius: max(centered_sensitivity_rows(sample, 500, radius)),
                               base.UNIT, 10**9, target=target)
    print("Centered remainder sensitivity, C=500 common cut sup (floor in 1e-12):", cap)
    for reason in base.MISSING_EXECUTION_EVIDENCE:
        print(f"- {reason}")
    print("- Q28-specific digit layout, prime/scale/rounded alignment predicates, physical fork and scratch fit")
    print("- all-root V/SSA101/SSA102 radii and a tighter execution-bound SSA101 alignment rounding radius")
    print("- bind actual component-one q29 coefficient words, h and centered reduction to the "
          "same SSA101 ciphertext, phase/head, ordered basis, scale state and key epoch")


if __name__ == "__main__":
    main()
