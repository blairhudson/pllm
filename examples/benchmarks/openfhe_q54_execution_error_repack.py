"""Conditional CPU-only source-side V repack for the Q54 4/1/1 schedule.

Run: PYTHONPATH=python python -B -m examples.benchmarks.openfhe_q54_execution_error_repack

The current provider rotates KV before masking and repeats after its drop.
This replay tests a different schedule. It does not certify a source radius,
encode masks, inspect actual key noise or drop remainders, or execute OpenFHE.
Wrap checks concern the decrypted polynomial, using inverse odd-root
embedding as in the shared wrap replay; RNS scratch stays modular.

The default replay checks generated seed 643. Explicit uniform clear
extents instead evaluate caller-supplied bounds without generating a sample.
The opt-in raw-prefix replay accumulates repeated V appends at Q25/2 and
divides a fresh copy of each prefix for SSA2.
For QKV integration, both disks must compare the same post-bias KV tile
to the same clear reference in physical A44 units. The selected
disk covers lane 1, half 0, active rows for all 64 features in every physical
replica and their conjugates. The global disk covers the entire KV tile,
including K, inactive rows, unused channels, the other half and any
physical padding. A logical-slot or pre-bias disk alone does not qualify.
"""

import argparse
from dataclasses import dataclass
from fractions import Fraction as F
from functools import cache
from hashlib import sha256
from math import ceil, floor, prod

import numpy as np

from benchmarks.research.rosetta_public_encoder import binary64
from examples.benchmarks import openfhe_q54_execution_error as base
from examples.benchmarks import openfhe_q54_execution_error_parameters as parameters
from examples.benchmarks import openfhe_q54_execution_error_repeat as repeat
from examples.benchmarks import openfhe_q54_execution_error_wrap as wrap


U, require = base.upstream, base.prior.require
N, ORBIT, PERIOD = repeat.N, repeat.ORBIT, repeat.PERIOD
STRIDE, ROWS, FEATURES, HALF = repeat.STRIDE, repeat.ROWS, repeat.FEATURES, repeat.HALF
SHAPES = repeat.SHAPES
PILOT, GATE = F("8.4e-6"), repeat.GATE
KV_CAP, V_CAP = F("2.1"), 1
MASK_ERROR, DROP_CAP = F(1, 2**29), repeat.DROP_CAP
ROTATIONS = (-32, 1, 4, 2048)
KEY_INDICES = (217217, 5, 625, 253953)


@dataclass(frozen=True)
class Profile:
    source_scale: F
    mask_scale: F
    product_scale: F  # Physical, before division. Metadata is nominal A25 squared.
    correction: F
    transition: repeat.Transition
    moduli: tuple[int, ...]
    switch_numerator: F

    @property
    def normalized(self):
        return self.product_scale / (self.transition.dropped_prime * self.transition.output_scale)

    @property
    def gain(self):
        return self.correction * self.normalized


def _profile(public):
    transition = repeat._transition(public)
    q, p = (tuple(prime for prime, _ in basis) for basis in (public.q, public.p))
    a44, a25 = public.scale(44), public.scale(25)
    correction = binary64(a25 / a44)
    digits = (len(q) + 1) // 2
    q25 = prod(q[:25])
    # Unsigned Q digit lift costs 25*Q25 per coefficient. Its convolution
    # against the key error costs N*39, and lifting to a root costs another N.
    # Each unsigned P lift costs len(p)*N at a root; only A multiplies s.
    digit = F(25 * 39 * N**2 * q25, prod(p))
    switch = wrap._switch_numerator(q[:25], p)
    require(25 <= digits == 27 and len(p) == 20 and digit == transition.digits[1]
            and switch == len(p) * N * (1 + base.S) + digit,
            "wrong Q25 HYBRID unsigned lift or single digit")
    require(abs(correction - 1) < F("1e-4") and transition.divided_metadata_scale == public.scale(24)
            and transition.big_scale == public.big(25), "wrong V nominal metadata transition")
    return Profile(a44, a25, a44 * a25, correction, transition,
                   tuple(prod(q[:n]) for n in range(24, 45)), switch)


@cache
def _check_source(source):
    repeat._checked_layout(source)
    begin = source.index("struct ResidentKV {")
    end = source.index("\n};", begin) + 3
    require(sha256(source[begin:end].encode()).hexdigest()
            == "00202fd8136949095749d37d5fed3f01c0d483b8fb3a2d1f3652ea9a58c67132"
            and "check_continuation_state(context_, tile, 44, true);" in source
            and U.QKV_TOWERS == 44, "wrong source or resident append state")
    exponents = 2 * np.asarray(repeat._roots(), dtype=np.int64) + 1
    for rotation, index in zip(ROTATIONS, KEY_INDICES, strict=True):
        require(index == pow(5, rotation % ORBIT, 2 * N)
                and np.array_equal(np.roll(exponents, -rotation), exponents * index % (2 * N)),
                "wrong physical rotation sign or automorphism key")
    # The physical orbit consists of one exponent from each conjugate pair.
    # Real mask/clear values and complex disk bounds cover the other orbit.


def _extent(box):
    require(np.all(np.isfinite(box)) and np.all(box[0] <= box[1]), "invalid clear endpoints")
    return F(float(np.max(np.abs(box))))


def _clear_kv(source, norm, table, rows):
    normalized, _, _ = U._program(norm, (U._point(source),), (U.Q,), U.RMS_TOWERS, rows=rows)
    require(normalized is not None, "generated RMS clear domain refused")
    pinned_v = U._qkv(table, normalized, rows)[3]
    normalized = tuple(v.reshape(U.TILE_WIDTH, ROWS) for v in normalized)
    require(all(not v[U.HIDDEN:].any() and not v[:, rows:].any() for v in normalized),
            "generated normalized padding differs")
    data = np.frombuffer(table, "<f8")
    offset = U.TILE_WIDTH**2 * rows
    diags = data[offset:-2 * PERIOD].reshape(U.TILE_WIDTH, U.TILE_WIDTH, rows)
    bias = data[-PERIOD:].reshape(U.TILE_WIDTH, ROWS)
    key_channels = np.arange(FEATURES) * (STRIDE // ROWS)
    channels = np.column_stack((key_channels, key_channels + 1)).ravel()
    padding = ~np.isin(np.arange(U.TILE_WIDTH), channels)
    require(not bias[padding].any() and not bias[:, rows:].any(), "nonzero KV bias padding")
    slots = np.zeros((2, U.TILE_WIDTH, ROWS))
    for row in range(rows):
        # Invert every output row of the wire table. Certify that uncomputed
        # output channels are structural zeros, including the unused half.
        weights = U._dense_weights(diags[:, :, row], np.arange(U.TILE_WIDTH),
                                   U.TILE_WIDTH, U.TILE_WIDTH, U.TILE_WIDTH)
        require(not weights[padding].any(), "nonzero KV projection padding")
        slots[:, channels, row] = np.asarray(U._dot(
            *(endpoint[None, :U.HIDDEN, row] for endpoint in normalized),
            weights[channels, :U.HIDDEN], bias[channels, row],
        ))[:, 0, :]
    return slots.reshape(2, PERIOD), pinned_v


@dataclass(frozen=True)
class Charges:
    live: F
    drift: F
    leakage: F
    switches: F
    drops: F

    @property
    def total(self):
        return self.live + self.drift + self.leakage + self.switches + self.drops


@dataclass(frozen=True)
class Phase:
    prefix: int
    magnitudes: tuple[F, F, F]  # Unrotated KV, clear V append, clear V cache.
    masks: int
    rotations: tuple[int, int, int, int]  # Baby, giant, common, repeat.
    pinned_rotations: tuple[int, int]  # Current Q25/1 or Q25/2, then Q24/1.
    adds: int  # Includes repeat and resident append when present.
    selected_slots: int  # Non-conjugate Q44 source slots before any rotation.
    live_slots: int  # Non-conjugate slots, across all 16 replicas.
    charges: Charges
    trace: tuple[wrap.Check, ...]


@dataclass(frozen=True)
class Term:
    tags: np.ndarray
    masks: int
    switches: int


def _union(left, right):
    require(not np.any((left != 0) & (right != 0)), "V live supports overlap")
    return left + right


def _destination(rows, prefix):
    dest = np.arange(STRIDE)
    token = (dest // ROWS + dest % ROWS) % (STRIDE // ROWS)
    dest = dest[(prefix - rows <= token) & (token < prefix)]
    return dest, token[dest] - (prefix - rows)


def _expected_tags(rows, prefix, count):
    dest, src_row = _destination(rows, prefix)
    feature = np.arange(FEATURES)[:, None] * STRIDE
    replicas = np.arange(0, ORBIT, PERIOD)[:, None, None]
    tags = np.zeros(ORBIT, dtype=np.int64)
    src = feature + ROWS + src_row
    tags[replicas + feature + dest] = 1 + count * ORBIT + replicas + src
    # +2048 reads the first half of the NEXT replica at a second-half
    # destination, including wrap across the last physical slot.
    tags[replicas + HALF + feature + dest] = 1 + count * ORBIT + (replicas + PERIOD) % ORBIT + src
    require(np.array_equal(tags != 0, np.tile(repeat._clear_append(rows, prefix), ORBIT // PERIOD)),
            "physical oracle differs from pinned clear V layout")
    return tags


def _selected_source(rows):
    logical = np.arange(ORBIT) % PERIOD
    row = logical % STRIDE - ROWS
    return (logical < HALF) & (0 <= row) & (row < rows)


def _repack(rows, prefix, count, check, *, baby_step=1):
    dest, src_row = _destination(rows, prefix)
    offset = STRIDE + src_row - dest
    feature = np.arange(FEATURES)[:, None] * STRIDE
    slots = np.arange(ORBIT)
    replicas = np.arange(0, ORBIT, PERIOD)[:, None, None]
    source = 1 + count * ORBIT + slots  # Padding gets unique poison tags too.
    visits = np.zeros(ORBIT, dtype=np.int64)
    rotations = [0, 0, 0, 0]
    adds = masks = 0

    def rotate(term, shift, stage):
        rotations[stage] += 1
        check(f"before rotate {shift:+}", term)
        result = Term(np.roll(term.tags, -shift), term.masks, term.switches + 1)
        check(f"after rotate {shift:+}", result)
        return result

    def add(left, right):
        nonlocal adds
        adds += 1
        result = Term(_union(left.tags, right.tags), left.masks + right.masks,
                      left.switches + right.switches)
        check("Q25 add", result)
        return result

    result = None
    for giant in range(int(max(offset)) // ROWS, -1, -1):
        if result is not None:
            result = rotate(result, ROWS, 1)
        for baby in range(ROWS):
            selected = offset == giant * ROWS + baby
            if not selected.any():
                continue
            # Native mask at j = feature + dest + giant*4; commute the
            # pre-mask permutation onto the public mask, reading j+o-28
            # when j denotes the final destination. Equivalently, at this
            # intermediate j read j+baby-28.
            at = (replicas + feature + dest[selected] + giant * ROWS + baby - 28) % ORBIT
            require(np.array_equal(at, replicas + feature + ROWS + src_row[selected]),
                    "source mask selects non-V coordinates")
            tags = np.zeros_like(source)
            tags[at] = source[at]
            require(np.count_nonzero(tags) == at.size, "aliased source slot within V mask")
            visits += tags != 0
            masks += 1
            term = Term(tags, 1, 0)
            check("mask plaintext", term)
            check("plaintext product", term)
            for _ in range(baby):
                term = rotate(term, baby_step, 0)
            result = term if result is None else add(result, term)
    # Every active source row routes to four destinations in each first half.
    # Prove the union and multiplicity against physical coordinates, without
    # reusing the destination/offset calculation or relying on clear zeros.
    require(np.array_equal(visits, ROWS * _selected_source(rows)),
            "source mask coverage differs from selected post-bias V support")
    result = rotate(rotate(result, -STRIDE, 2), ROWS, 2)
    repeated = add(result, rotate(result, HALF, 3))
    require(np.array_equal(repeated.tags, _expected_tags(rows, prefix, count)),
            "proposed tagged V append differs from pinned physical layout")
    require(repeated.masks == 2 * masks and repeated.switches == 2 * sum(rotations) - 1,
            "repeat ancestry charge differs from V operation counts")
    return repeated, masks, tuple(rotations), adds


@cache
def _generated_magnitude_ratios(source):
    """Cache only integer limbs so replay diagnostics never alias cached values."""
    staged, binding, skip = U._generated_composition_operands()
    candidate = U._checked_generated_candidate(staged, binding, skip)
    cache_box = np.zeros((2, ORBIT))
    result = []
    for count, ((rows, prefix), (packed, norm, table, program, _)) in enumerate(
        zip(SHAPES, candidate.phases, strict=True)
    ):
        require(sha256(program).hexdigest() == U._DELAYED_VALUE_PROGRAMS[count],
                "wrong generated SSA2 consumer program")
        kv, values = _clear_kv(packed, norm, table, rows)
        tags = _expected_tags(rows, prefix, count)
        routed = np.where(tags != 0, kv[:, (tags - 1) % PERIOD], 0)
        pinned = np.tile(U._repack(tuple(values), rows, prefix, query=False, gain=1),
                         (1, ORBIT // PERIOD))
        require(np.array_equal(U._times(tuple(routed), U._point(1)), pinned),
                "generated directed V endpoints differ")
        cache_box = _union(cache_box, routed)
        caps = _extent(kv), _extent(routed), _extent(cache_box)
        require(caps[0] <= KV_CAP and max(caps[1:]) <= V_CAP, "generated KV/V magnitude exceeds pilot")
        result.append(tuple(cap.as_integer_ratio() for cap in caps))
    return tuple(result)


def replay(radius=PILOT, *, global_radius=None, compensate=True):
    """Bound every SSA2 root using selected V and global post-bias KV disks.

    Omitting global_radius uses the original common radius. The replay
    generates all masks and routes internally; only exact radii enter.
    """
    return _replay(radius, radius if global_radius is None else global_radius, V_CAP, KV_CAP,
                   compensate=compensate, generated=True)


def conditional_uniform_envelope(radius, *, global_radius, clear_v_extent, clear_kv_extent,
                                 compensate=True):
    """Bound 4/1/1 SSA2 given unverified post-bias Q44 bounds uniform over all phases.

    The selected V extent and radius cover all selected roots; the KV
    extent and radius cover all roots, including padding. Both include
    physical replicas and conjugates. This does not inspect clear data or
    establish that the assumptions hold for any particular input.
    """
    return _replay(radius, global_radius, clear_v_extent, clear_kv_extent,
                   compensate=compensate, generated=False)


def conditional_prefix_envelope(radius, *, global_radius, clear_v_extent, clear_kv_extent,
                                structured=False):
    """Bound SSA2 from independent divisions of the raw Q25/2 V prefixes.

    Clear extents and radii have the same scope as in the uniform envelope.
    Structured leakage also assumes the physical clear support and exact
    nearest coefficient encoding of the periodic masks.
    """
    require(type(structured) is bool, "invalid structured mask control")
    return _replay(radius, global_radius, clear_v_extent, clear_kv_extent,
                   compensate=True, generated=False, raw_prefix=True, structured=structured)


def _replay(radius, global_radius, clear_v_extent, clear_kv_extent, *, compensate, generated,
            raw_prefix=False, structured=False):
    selected = F(base._snapshot_radius(radius, "expected exact nonnegative selected source radius"))
    global_kv = F(base._snapshot_radius(
        global_radius, "expected exact nonnegative global KV radius"
    ))
    v_extent = F(base._snapshot_radius(clear_v_extent, "expected exact nonnegative clear V extent"))
    kv_extent = F(base._snapshot_radius(clear_kv_extent, "expected exact nonnegative clear KV extent"))
    require(global_kv >= selected, "global KV radius must cover selected V radius")
    require(kv_extent >= v_extent, "clear KV extent must cover clear V extent")
    require(type(compensate) is bool, "invalid scale compensation control")
    profile = _profile(parameters.public_profile())
    if structured:
        from examples.benchmarks.openfhe_q54_repack_support import prefix_mask_mass

        prefix_mask_error = min(MASK_ERROR, F(PERIOD, 1) / profile.mask_scale)
    # Compare with a stale scale assumption (input treated as nominal A25).
    correction = profile.correction if compensate else F(1)
    gain = correction * profile.normalized
    switch = profile.switch_numerator
    scale_out = profile.transition.output_scale
    drop = profile.transition.rounding
    kv_magnitude = kv_extent + global_kv
    mask_noise = MASK_ERROR * kv_magnitude
    cache_term = Term(np.zeros(ORBIT, dtype=np.int64), 0, 0)
    phases = []
    source = base._PROVIDER.read_text()
    _check_source(source)
    if generated:
        magnitude_ratios = _generated_magnitude_ratios(source)
    else:
        ratios = (kv_extent.as_integer_ratio(), v_extent.as_integer_ratio(), v_extent.as_integer_ratio())
        magnitude_ratios = (ratios,) * len(SHAPES)
    for ordinal, ((rows, prefix), ratios) in enumerate(zip(SHAPES, magnitude_ratios, strict=True)):
        trace = []

        def strict(state, towers, scale, clear, error):
            trace.append(wrap._strict_check(prefix, None, 2, state, towers,
                                            profile.moduli[towers - 24], scale, clear, error))

        strict("source input", 44, profile.source_scale, kv_extent, global_kv)
        for towers in range(43, 24, -1):
            strict("exact level restriction", towers, profile.source_scale, kv_extent, global_kv)

        def product_error(term, leakage):
            return (correction * selected + leakage
                    + term.switches * switch / profile.product_scale)

        def check(state, term):
            if state == "mask plaintext":
                strict(state, 25, profile.mask_scale, correction, MASK_ERROR)
            else:
                # At most one ideal masked source per slot at EVERY state.
                # Coarse leakage for intermediates includes zero mask slots
                # and all ancestry, including both repeat legs.
                strict(state, 25, profile.product_scale, correction * v_extent,
                       product_error(term, term.masks * mask_noise))

        def check_remainder(state, term, leakage):
            strict(state, 25, profile.product_scale, correction * v_extent,
                   product_error(term, leakage) + drop / profile.normalized)

        def charges(term, leakage, n_drops):
            # Live source error and signed gain drift travel on disjoint
            # supports through repeat and all cache appends; each costs once.
            return Charges(gain * selected, abs(gain - 1) * v_extent,
                           leakage * profile.normalized,
                           term.switches * switch / (profile.transition.dropped_prime * scale_out),
                           n_drops * drop)

        term, n_masks, rotations, adds = _repack(rows, prefix, ordinal, check)
        # The pinned path uses the same nonempty offsets and giant loop, but
        # rotates lane 1 by +4 and -32, materializes all three shared babies
        # before masking, and performs its repeat only after the drop.
        pinned_rotations = (2 + (ROWS - 1) + rotations[1], 1)
        if raw_prefix:
            check("raw append", term)
        else:
            check("single pre-drop", term)
            append_leakage = term.masks * mask_noise
            check_remainder("pre-division with centered remainder", term, append_leakage)
            append = charges(term, append_leakage, 1)
            strict("single drop / canonical metadata", 24, scale_out, v_extent, append.total)

        cache_term = Term(_union(cache_term.tags, term.tags), cache_term.masks + term.masks,
                          cache_term.switches + term.switches)
        leakage = cache_term.masks * mask_noise
        if raw_prefix:
            if ordinal:
                check("raw prefix add", cache_term)
            if structured:
                mass = prefix_mask_mass(prefix, clear_v_extent=v_extent, clear_kv_extent=kv_extent,
                                        global_radius=global_kv)
                require(type(mass) is F and 0 <= mass <= cache_term.masks * kv_magnitude,
                        "structured prefix mask mass exceeds uniform bound or is invalid")
                leakage = mass * prefix_mask_error
            # Only the SSA2 copy is divided. The raw owner and all its
            # transports survive without any rounding charge for the next append.
            check_remainder("raw prefix pre-division with centered remainder", cache_term, leakage)
            resident = charges(cache_term, leakage, 1)
            strict("raw prefix copy drop / SSA2", 24, scale_out, v_extent, resident.total)
        else:
            resident = charges(cache_term, leakage, ordinal + 1)
            strict("resident cache / SSA2", 24, scale_out, v_extent, resident.total)
        live_slots = int(np.count_nonzero(cache_term.tags))
        require(live_slots == ORBIT * prefix // (STRIDE // ROWS), "wrong resident prefix coverage")
        magnitudes = tuple(F(*ratio) for ratio in ratios)
        phases.append(Phase(prefix, magnitudes, n_masks, rotations, pinned_rotations, adds + (ordinal != 0),
                            int(np.count_nonzero(_selected_source(rows))), live_slots,
                            resident, tuple(trace)))
    return profile, tuple(phases)


def global_radius_limit(radius=PILOT):
    """Largest uniform global radius admitted by this bound, or None.

    Only the mask-leakage term depends on the global disk after masking.
    Every append increases the cumulative nonnegative mask, switch and
    drop charges, so solving the third inequality suffices. Also check
    strict centered wrap at equality instead of assuming it from the gate.
    """
    selected = F(base._snapshot_radius(radius, "expected exact nonnegative selected source radius"))
    profile, phases = replay(selected)
    total = phases[-1].charges.total
    if total > GATE:
        return None
    slope = 2 * sum(phase.masks for phase in phases) * MASK_ERROR * profile.normalized
    limit = selected + (GATE - total) / slope
    _, boundary = replay(selected, global_radius=limit)
    require(boundary[-1].charges.total == GATE, "split-disk boundary differs from replay")
    return limit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-radius", type=F, default=PILOT, help="selected post-bias V radius")
    parser.add_argument("--global-radius", type=F, help="all-root KV radius; defaults to source radius")
    parser.add_argument("--clear-v-extent", type=F, help="uniform clear V extent (requires clear KV extent)")
    parser.add_argument("--clear-kv-extent", type=F, help="uniform clear KV extent (requires clear V extent)")
    parser.add_argument("--raw-prefix", action="store_true", help="one drop of a raw V prefix copy per SSA2")
    parser.add_argument("--structured-masks", action="store_true",
                        help="bound raw prefix leakage using physical mask support and nearest encoding")
    args = parser.parse_args()
    if args.structured_masks and not args.raw_prefix:
        parser.error("--structured-masks requires --raw-prefix")
    if args.raw_prefix and (args.clear_v_extent is None or args.clear_kv_extent is None):
        parser.error("--raw-prefix requires both --clear-v-extent and --clear-kv-extent")
    if (args.clear_v_extent is None) != (args.clear_kv_extent is None):
        parser.error("--clear-v-extent and --clear-kv-extent must be supplied together")
    global_kv = args.source_radius if args.global_radius is None else args.global_radius
    generated = args.clear_v_extent is None
    if generated:
        profile, phases = replay(args.source_radius, global_radius=global_kv)
        v_extent, kv_extent = V_CAP, KV_CAP
        label = "Generated 4/1/1 V only"
    elif args.raw_prefix:
        v_extent, kv_extent = args.clear_v_extent, args.clear_kv_extent
        profile, phases = conditional_prefix_envelope(
            args.source_radius, global_radius=global_kv, clear_v_extent=v_extent, clear_kv_extent=kv_extent,
            structured=args.structured_masks,
        )
        masks_label = "structured" if args.structured_masks else "uniform"
        label = f"Conditional raw-prefix 4/1/1 V only ({masks_label} masks, caller-supplied bounds)"
    else:
        v_extent, kv_extent = args.clear_v_extent, args.clear_kv_extent
        profile, phases = conditional_uniform_envelope(
            args.source_radius, global_radius=global_kv, clear_v_extent=v_extent, clear_kv_extent=kv_extent
        )
        label = "Conditional uniform 4/1/1 V only (caller-supplied bounds)"
    a24 = profile.transition.output_scale
    print(f"{label}: {ORBIT} physical slots and conjugates, {ORBIT // PERIOD} replicas")
    print(f"Q44/1 A44={profile.source_scale} -> Q25/1 retaining A44 -> Q25/2 "
          f"nominal metadata={profile.transition.big_scale} -> Q24/1 A24={a24}; two components")
    print(f"A25={profile.mask_scale}, q25={profile.transition.dropped_prime}, "
          f"gain correction={profile.correction}, k-1={profile.gain - 1}")
    print(f"Rotation keys: {dict(zip(ROTATIONS, KEY_INDICES, strict=True))}")
    print(f"Assume selected V radius={args.source_radius}, global KV radius={global_kv}, "
          f"clear KV<={kv_extent}, clear V<={v_extent}, mask error<={MASK_ERROR}, "
          f"secret<={base.S}, digit noise coefficients<=39, independent C{DROP_CAP} drops.")
    if args.structured_masks:
        print(f"Prefix leakage also assumes physical clear support and exact nearest coefficient "
              f"encoding of periodic masks: error <= min({MASK_ERROR}, {PERIOD}/A25).")
    for phase in phases:
        worst = min(check.headroom for check in phase.trace if check.headroom is not None)
        verdict = "PASS" if phase.charges.total <= GATE else "NOT CERTIFIED"
        print(f"prefix {phase.prefix}: clear KV/V append/V cache "
              f"<={tuple(ceil(cap * 10**9) for cap in phase.magnitudes)}e-9; "
              f"selected {phase.selected_slots}, resident live {phase.live_slots}; "
              f"{phase.masks} masks, rotations {phase.rotations}, {phase.adds} adds, one drop")
        print(f"  pinned rotations Q25/Q24: {phase.pinned_rotations}")
        print(f"  {len(phase.trace)} centered checks, min {worst} bits; "
              f"SSA2 <= {ceil(phase.charges.total * 10**15)}e-15: {verdict}")
    switch = profile.switch_numerator / (profile.transition.dropped_prime * a24)
    transported_masks = 2 * sum(phase.masks for phase in phases)
    transported_switches = sum(2 * sum(phase.rotations) - 1 for phase in phases)
    drop_terms = "one drop term per SSA2 copy" if args.raw_prefix else f"{len(phases)} drop terms"
    print(f"Three appends: 1 live leg, {transported_masks} mask leakage terms, "
          f"{transported_switches} transported switch terms, {drop_terms}.")
    print(f"Per Q25 switch <= {ceil(switch * 10**22)}e-22 after division")
    print(f"Per drop <= {ceil(profile.transition.rounding * 10**13)}e-13")
    if generated:
        limit = global_radius_limit(args.source_radius)
        if limit is None:
            print("No global radius >= selected passes this uniform bound.")
        else:
            max_units = floor(limit * 10**12)
            min_units = ceil(args.source_radius * 10**12)
            if max_units < min_units:
                print("No admissible 1e-12 grid point for the uniform global KV radius.")
            else:
                print(f"Uniform global KV limit in 1e-12 units: {max_units} within bound; "
                      f"{max_units + 1} exceeds bound.")
    print("Obligations: bind both disks to the same post-bias Q44 KV owner and clear reference "
          "(selected includes all replicas/conjugates; global includes padding), "
          "encoded masks (including zeros/replicas), actual Q25 "
          "two-component metadata and matching keys, each new C500 remainder, and cache custody in "
          "a linked implementation. No encrypted, downstream or activation result.")


if __name__ == "__main__":
    main()
