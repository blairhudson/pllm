"""CPU-only error budget for the generated Q54 reordered delayed-value route.

Run from the repo root with PYTHONPATH=python and one BLAS thread:
    python -B -m examples.benchmarks.openfhe_q54_execution_error

Scope: seed 643, fourfold O/skip, mathematical Q20 decryption divided by
four, before the tail and client Decode. Source audit: ba85b759, OpenFHE
b59e1f29; see q54_value_bound.md and q54_projection_bound.md. The delayed
path is dormant. The linked parser, public drop, and ownership checks do
not verify an encrypted execution or any of the input radii below.

Conditional model: one honest native64 FLEXIBLEAUTO/HYBRID context,
noise scale one, 54Q/20P in 27-limb digits, successful key/Skip noise
coefficients <=39, matching secret root sup <=4096, actual nominal scales
within the existing scale window, product/alignment drift <=2e-12
(including SSA117's Q27 -> Q26 alignment), and encoder error <=2^-29.
No caller digest, status bit, or measurement is accepted as evidence.
"""

from copy import deepcopy
from dataclasses import dataclass, fields, is_dataclass
from fractions import Fraction as F
from functools import cache
from hashlib import sha256
from math import gcd, prod
from pathlib import Path
from struct import unpack_from
import sys

import numpy as np

from examples.benchmarks import openfhe_fixed_upstream as upstream
from examples.benchmarks import openfhe_q54_error_bound as prior
from examples.benchmarks.openfhe_q54_lift_bound import P_BASIS, ceil_sqrt


D, E, DRIFT, UNIT = prior.SCALE_FLOOR, prior.ENCODER_ERROR, prior.DRIFT, prior.STEP
N, S = prior.N, 4096
CUTS = (2, 103, 125)  # resident V, weights W, scaled reciprocal I
VALUE_NODES = (*CUTS, 126, 133, 137, 138)
_PROVIDER = Path(__file__).resolve().parents[2] / "benchmarks/native/openfhe_refresh/provider_probe.cpp"
# These regions are audited source only. They do not attest a build or key epoch.
_OWNERSHIP_PINS = (
    ("void require_spooled_attention_rotation(", "\n}",
     "364ff66d0bdcd74328c6d480cfcac29a180813cf2e5263562ce96db1235a5916"),
    ("const EvalKey<DCRTPoly>& borrow_attention_rotation(", "\n    }",
     "2bf5ed107222a66a2fb7eaa7527ce3f91e71ac14aa5f0152bc0d4e4c4f16ea03"),
    ("void require_loaded_attention_keys(", "\n    }",
     "7b31302c8df24804a85d1d1495838eab53a1ba49d1c0feeab51007fd4af71b8d"),
    ("class GeneratedQ54Evaluator {", "\n};",
     "8c3f5201bdb746a9033a64c2578db75f9f0fcb37a25e7c59d8166260addb34b9"),
    ("\nclass Q54ModeledProjection {", "\n};",
     "92bd4f24125b587cefabaaf2c7f7338b796e734cd993d4863744934c0ba3029e"),
    ("write_generated_q54_request(", "\n}",
     "af1ac6d1b170827326c0231f6644f540d4340cca06792e19b3882a9a682d8ab3"),
    ("Q54AttentionOrder q54_reordered_attention_order()", "\n}",
     "d9dca520a3fc268b7c71b39b7d11a9cc79d6eb2d4ea866b102edfd44f5a9c055"),
    ("void check_packed_ciphertext_state(", "\n}",
     "77ae1f9c100569332be42ec0dad505ab703f42b77000f99f2ee65c7e2b83b9b1"),
    ("struct PackedPostDrop {", "\nuint32_t admit_packed_liveness(",
     "6f6add6482b9747e73e8fd5637984403798f16d1bddb632fcbf9e2d0de0ebda5"),
    ("struct Q54AttentionState {", "\nCiphertext<DCRTPoly> evaluate_packed_plan(",
     "e318cb2b9fc646adcd1ceeaffcbe13da8d42cd139bd86ad461298d1e3af7d12e"),
    ("void check_q54_modeled_attention_scales(", "{132, 4, 4},\n}};",
     "a6967e9b5228ba737959fdc76a4aecffee3727894b83de29881f6b4eb019042d"),
    ("Q54ReorderedAttention remap_q54_attention_schedule(", "\n}",
     "ccf119c9bf64e64f74bfd6621eaef2303b745dc12c4b1366323f693abc2d6eb1"),
    ("Q54ReorderedAttention remap_q54_delayed_attention(", "\n}",
     "b89f2c3ae72e3bd4a7d8e4aba4ce902eb5482e2142aad3752e2b15e3bc09b738"),
    ("uint32_t admit_q54_attention_schedule(", "\n}",
     "79e0b44121ecf2f33ff5fd69faf556828e22a822521d3c11f765122bde312fb1"),
    ("uint32_t admit_q54_reordered_attention(", "\n}",
     "5cdbb8958433ca8fa3d486d19b0ff339760bc3881f1c35dae63818d04a6475f3"),
    ("class Q54DelayedValueAttention {", "\n};",
     "291c16ed8017ae82eaed2e545465dea738acb9adc8fe544ebc1c21ccebc1d627"),
    ("class Q54ModeledAttention {", "\n};",
     "3cb594135c9d745800b52ce4a894399a28a18926a8bd84e4b08bb173ea9899e3"),
    ("uint32_t admit_packed_liveness(", "\n}",
     "d8de07b41a0adde59043e7887d26506443894d18c40f64e1c0c6d1986cc8e25f"),
)
MISSING_EXECUTION_EVIDENCE = (
    "independent execution binding and completion for all six reordered heads, including "
    "Source, repack, cumulative resident KV, exact key epoch/owners, and Skip",
    "all-root complex input radii at V/Q24, W/Q27, I/Q23; upstream centered no-wrap",
    "actual basis, scale and alignment factors; exact modular operations and local no-wrap",
    "actual scalar and packed c, O and Skip encoder radii; matching secret norm and key/Skip noise caps",
)


@dataclass(frozen=True)
class Phase:
    prefix: int
    active_rows: int
    program: str
    source: str
    skip: str


@dataclass(frozen=True)
class InputCut:
    phase: Phase
    head: int | None  # None is the shared resident V owner.
    ssa: int
    towers: int
    digest: str


@dataclass(frozen=True)
class Switch:
    # A use of a key, not a distinct key. Head identifies the use within a
    # single phase. Offsets describe downstream uses of the injected error.
    stage: str
    site: int
    substep: int
    rotation: int | None
    towers: int
    degree: int
    offsets: tuple[int, ...]

    @property
    def key_index(self):
        return 0 if self.rotation is None else pow(5, self.rotation, 2 * N)


@dataclass(frozen=True)
class Head:
    phase: Phase
    index: int
    cut_digests: tuple[str, ...]
    caps: tuple[F, ...]
    switches: tuple[Switch, ...]
    reciprocal: tuple["ReciprocalOp", ...]
    weight_inputs: tuple[F, F]  # SSA101/Q30, SSA102/Q28 before alignment
    input_cuts: tuple[InputCut, InputCut, InputCut]  # V, SSA101, SSA102


@dataclass(frozen=True)
class ReciprocalOp:
    ssa: int
    opcode: int
    left: int
    rhs: int
    towers: int
    clear: F
    rotations: tuple[Switch, ...]


@dataclass(frozen=True)
class Projection:
    weight_l2: F
    encoded_l2: F
    baby_gain: F
    giant_count: int
    max_weight_sum: F


@dataclass(frozen=True)
class Replay:
    heads: tuple[Head, ...]
    projections: tuple[Projection, ...]
    clear_rows: tuple[F, ...]
    source_endpoints: tuple[bytes, ...]  # Ordered by source_cut_sites; both real endpoints.
    programs: tuple[bytes, ...]


def _ceil_units(value):
    return -(-value // UNIT)


def _l2_upper(values):
    # ceil(sqrt(x)) == ceil(sqrt(ceil(x))) for nonnegative x.
    return UNIT * ceil_sqrt(_ceil_units(sum(x * x for x in values) / UNIT))


def _check_source(source):
    # Parity-only regions from the prior experiment are unrelated to this budget.
    shared = tuple(pin for pin in prior.SOURCE_PINS
                   if "parity" not in pin[0] and "prefill" not in pin[0])
    for start, end, digest in (*shared, *_OWNERSHIP_PINS):
        begin = source.find(start)
        finish = source.find(end, begin + len(start)) if begin >= 0 else -1
        prior.require(finish >= 0 and sha256(source[begin:finish + len(end)].encode()).hexdigest() == digest,
                      f"audited Q54 source region differs: {start}")


def _value_switches(program, schedule):
    """Propagate each physical injection to the raw SSA133, before the drop."""
    upstream._check_delayed_value_schedule(program, schedule)
    records = upstream._audit_packed_wire(program, "Q54 execution error")
    prior.require(unpack_from("<HHHd", records[137 - 3]) == (3, 136, 0, 1.9388229855976111),
                  "scaled value plaintext differs")
    by_ssa = dict.fromkeys(range(126, 134))
    by_ssa[126] = {(126, 0): (0,)}
    rotations = {}
    for node in schedule[1:]:
        op, left, rhs = unpack_from("<HHH", records[node.ssa - 3])
        terms = by_ssa[left].copy()
        if op == 5:
            for substep, rotation in enumerate(node.rotations):
                terms = {site: tuple(offset + rotation for offset in offsets)
                         for site, offsets in terms.items()}
                site = node.ssa, substep
                rotations[site] = rotation
                terms[site] = (0,)
        else:
            prior.require(op == 0, "unexpected delayed value operation")
            for site, offsets in by_ssa[rhs].items():
                terms[site] = terms.get(site, ()) + offsets
        by_ssa[node.ssa] = terms
    terminal = by_ssa[133]
    prior.require(terminal[126, 0] == tuple(range(0, 32, 4))
                  and len(rotations) == 7 and all(step == 4 for step in rotations.values()),
                  "unexpected physical delayed value window")
    return (
        *(Switch("Attention", *site, rotations.get(site), 24, 2, terminal[site])
          for site in ((126, 0), *rotations)),
        Switch("Attention", 138, 0, None, 22, 2, (0,)),
    )


def _reciprocal_ops(local, cap):
    # This separate branch turns W into I. Its seven +4 switches are still
    # at degree one, Q27, and do not benefit from the delayed Q24 rescale.
    result = []
    for ssa in range(104, 126):
        op, left, rhs = unpack_from("<HHH", local["records"][ssa - 3])
        towers = local["levels"][ssa]
        rotations = upstream.ROTATION_CHAINS.get(rhs, (rhs,)) if op == 5 else ()
        sites = tuple(Switch("Attention/reciprocal", ssa, n, step, towers, 1, (0,))
                      for n, step in enumerate(rotations))
        result.append(ReciprocalOp(ssa, op, left, rhs, towers, cap(ssa), sites))
    rotations = tuple(site for node in result for site in node.rotations)
    prior.require(len(rotations) == 7 and all(s.towers == 27 and s.key_index == 625 for s in rotations),
                  "reciprocal switch schedule differs")
    return tuple(result)


def _projection(diagonals):
    """Recover the BSGS weights actually read at each of 128 output features."""
    features, width, babies, stride = prior.FEATURES, upstream.WIDTH, prior.BABIES, prior.STRIDE
    giants = features // babies
    diagonals = tuple(tuple(abs(F(float(x))) for x in step) for step in diagonals)
    prior.require(len(diagonals) == features
                  and all(len(step) == width and any(step) and max(step) <= 4 * prior.WEIGHT
                          for step in diagonals), "projection shape, skipped term or weight bound differs")
    row_sums = tuple(
        sum(diagonals[g * babies + b][(out + g * babies) % width]
            for g in range(giants) for b in range(babies))
        for out in range(width)
    )
    # Baby switch j is shared by every subsequent baby in each giant.
    # Giant switches act on the degree-two accumulator; each existing error
    # is subsequently permuted, never replicated by the Horner chain.
    baby_gain = sum(b * (max(diagonals[g * babies + b]) + E)
                    for g in range(giants) for b in range(babies))
    projection = Projection(_l2_upper(row_sums), _l2_upper(tuple(x + features * E for x in row_sums)),
                            baby_gain, giants - 1, sum(map(max, diagonals)))
    switches = (
        *(Switch("Attention/O-baby", b, 0, stride, 21, 1, (0,)) for b in range(1, babies)),
        *(Switch("Attention/O-giant", g, 0, stride * babies, 21, 2, (0,))
          for g in reversed(range(giants - 1))),
    )
    return projection, switches


@cache
def _regenerate_replay(source):
    _check_source(source)
    staged, binding, skip = upstream._generated_composition_operands()
    candidate = upstream._checked_generated_candidate(staged, binding, skip)
    upstream._split_generated_candidate(candidate)  # verify both exact full-arm wire pins
    output = np.frombuffer(candidate.output, "<f8").reshape(2, prior.FEATURES, upstream.WIDTH)
    projections, projection_switches = zip(*map(_projection, np.ldexp(output, 2)), strict=True)
    phases = {}
    for ordinal, ((rows, prefix), (source, _, _, program, residual)) in enumerate(
        zip(upstream.TWO_DECODE_SHAPES, candidate.phases, strict=True)
    ):
        phase = Phase(prefix, rows, sha256(program).hexdigest(),
                      sha256(np.asarray(source, dtype="<f8").tobytes()).hexdigest(),
                      sha256(residual).hexdigest())
        prior.require(phase.program == upstream._DELAYED_VALUE_PROGRAMS[ordinal],
                      "attention phase program differs")
        phases[prefix] = phase, _value_switches(program, upstream._delayed_value_schedule(program))
    heads = []
    source_endpoints = {}
    resident_v = None

    def observe(frame, event, result):
        nonlocal resident_v
        if event != "return" or frame.f_code is not upstream._program.__code__:
            return
        local = frame.f_locals
        prefix = local["prefix"]
        if prefix is None:
            return
        phase, switches = phases[prefix]
        index = len(heads) % 2
        caller = frame.f_back
        prior.require(local["rows"] == phase.active_rows and local["execution_order"] == upstream._DELAYED_VALUE_ORDER
                      and sha256(local["data"]).hexdigest() == phase.program
                      and caller is not None and caller.f_code is upstream._replay_candidate.__code__
                      and caller.f_locals["head"] == index and caller.f_locals["resident_prefix"] == prefix
                      and result[0] is local["values"][138], "replay head binding differs")
        levels = tuple(local["levels"][ssa] for ssa in VALUE_NODES)
        prior.require(levels == (24, 27, 23, 24, 23, 22, 21) and local["levels"][101:103] == [30, 28]
                      and unpack_from("<HHH", local["records"][100]) == (1, 101, 102),
                      "replay value levels or SSA103 inputs differ")
        def cap(ssa):
            box = local["values"][ssa]
            prior.require(all(len(v) == prior.SLOTS and np.isfinite(v).all()
                              and np.array_equal(*np.split(v, 2)) for v in box),
                          "replay all-slot extent or packed replicas differ")
            return max(F(float(np.max(np.abs(v)))) for v in box)

        def endpoints(ssa):
            # Hash both directed clear endpoints, in canonical C-order binary64.
            return np.asarray(local["values"][ssa], dtype="<f8", order="C").tobytes()

        def digest(ssa):
            return sha256(endpoints(ssa)).hexdigest()

        caps = tuple(map(cap, VALUE_NODES))
        weight_inputs = (cap(101), cap(102))
        cut_digests = tuple(map(digest, CUTS))
        v = local["inputs"][2]
        prior.require(v is local["values"][2] and v is caller.f_locals["v"], "resident V replay owner differs")
        if index:
            prior.require(v is resident_v and heads[-1].phase == phase
                          and heads[-1].cut_digests[0] == cut_digests[0],
                          "resident V replay inputs differ across heads")
        resident_v = v
        v_cut = heads[-1].input_cuts[0] if index else InputCut(phase, None, 2, levels[0], cut_digests[0])
        input_cuts = (v_cut, *(InputCut(phase, index, ssa, local["levels"][ssa], digest(ssa))
                               for ssa in (101, 102)))
        for cut in input_cuts:
            box = endpoints(cut.ssa)
            prior.require(source_endpoints.setdefault(cut, box) == box, "resident endpoint bytes differ")
        heads.append(Head(phase, index, cut_digests, caps, switches + projection_switches[index],
                          _reciprocal_ops(local, cap), weight_inputs, input_cuts))

    previous = sys.getprofile()
    sys.setprofile(observe)
    try:
        report, _ = upstream._replay_candidate(staged, binding, candidate.wire, candidate,
                                               fourfold=True, delayed_value=True)
    finally:
        sys.setprofile(previous)
    prior.require(report["status"] == "deterministic-slack" and report["sha256"] == prior.CLEAR_WIRE
                  and tuple((h.phase.prefix, h.index) for h in heads) ==
                  tuple((prefix, head) for prefix in (4, 5, 6) for head in range(2))
                  and tuple(row["position"] for row in report["rows"]) == tuple(range(6))
                  and all(tuple(h["live_towers"] for h in phase["delayed_value_logical_attention"]) == (412, 389)
                          for phase in report["phases"]), "delayed replay coverage or owner quote differs")
    return Replay(heads=tuple(heads), projections=projections,
                  clear_rows=tuple(F(row["l2_upper"]) for row in report["rows"]),
                  source_endpoints=tuple(source_endpoints.values()),
                  programs=tuple(phase[3] for phase in candidate.phases))


def _copy_replay(replay):
    # Fraction.__deepcopy__ returns self, but Python allows its private
    # numerator and denominator to be reassigned. Seed independent leaves.
    memo = {}

    def copy_rationals(value):
        if type(value) is F:
            memo[id(value)] = F(value.numerator, value.denominator)
        elif isinstance(value, tuple):
            for item in value:
                copy_rationals(item)
        elif is_dataclass(value):
            for field in fields(value):
                copy_rationals(getattr(value, field.name))

    copy_rationals(replay)
    return deepcopy(replay, memo)


def generated_replay():
    return _copy_replay(_regenerate_replay(_PROVIDER.read_text()))


def _same_replay_value(candidate, trusted):
    # Walk the closed replay schema before comparing leaves. In particular,
    # never pass a cached value to caller-defined equality.
    if type(candidate) is not type(trusted):
        return False
    if type(trusted) is F:
        numerator = getattr(candidate, "numerator", None)
        denominator = getattr(candidate, "denominator", None)
        return (type(numerator) is int and numerator == trusted.numerator
                and type(denominator) is int and denominator == trusted.denominator)
    if isinstance(trusted, tuple):
        return len(candidate) == len(trusted) and all(
            _same_replay_value(a, b) for a, b in zip(candidate, trusted, strict=True)
        )
    if is_dataclass(trusted):
        return all(_same_replay_value(getattr(candidate, field.name, None), getattr(trusted, field.name))
                   for field in fields(trusted))
    return candidate == trusted


def _trusted_replay(replay):
    # Compare every field to independent source/wire regeneration. Use only
    # a detached copy of the regenerated object for arithmetic, never the
    # supplied containers or the cached graph itself.
    generated = _regenerate_replay(_PROVIDER.read_text())
    prior.require(_same_replay_value(replay, generated),
                  "generated replay differs from trusted source and wire")
    return _copy_replay(generated)


def _switch_noise(towers):
    # One active digit at these sites. Unsigned Q lift can reach n*Q, not Q/2.
    # For Q25–Q27 use an upper bound of 2^43 per additional limb (conditional).
    q_over_p = F(prod(upstream._Q24_MODULI[:towers]) * 2**(43 * max(0, towers - 24)), prod(P_BASIS))
    prior.require(21 <= towers <= 27 and q_over_p <= F(1, 2**(140 - 43 * max(0, towers - 24))),
                  "one-digit Q/P profile differs")
    return towers * 39 * N**2 * q_over_p


def _switch_l2(towers, degree):
    # Both unsigned P lifts have coefficient bound 20P. Divide by the
    # *physical* scale: degree two at Q24 buys another factor of D.
    return (20 * N * (1 + S) + _switch_noise(towers)) / D**degree


def _round_l2():
    return F(N * (1 + S), 2) / D


def _routed_l2(offsets):
    # Distinct same-sign odd roots, so one conjugate half has half the
    # squared norm. Offset wrap is N/2, never the 4096-slot clear period.
    prior.require(len({offset % (N // 2) for offset in offsets}) == len(offsets),
                  "routed switch offsets alias")
    return _l2_upper((F(1, 2),) * (2 * len(offsets)))


def _rescale(clear, radius, gain=1 + DRIFT, drift=DRIFT):
    return gain * radius + drift * clear + _round_l2()


def _product(left, left_error, right, right_error):
    return left * right_error + right * left_error + left_error * right_error


def _reciprocal_radius(head, w_radius, per_switch_sup, *, window_radius=None):
    """Transfer W or an already-reduced SSA110 window to I."""
    if window_radius is None:
        values = {103: (27, head.caps[1], w_radius)}
        operations = head.reciprocal
    else:
        window = head.reciprocal[110 - 104]
        prior.require(window.ssa == 110 and window.towers == 27, "reciprocal window changed")
        values = {110: (27, window.clear, window_radius)}
        operations = head.reciprocal[111 - 104:]
    for node in operations:
        level, clear, radius = values[node.left]
        if node.opcode in (0, 1):
            other, rhs, erhs = values[node.rhs]
            n = min(level, other)
            prior.require(level == other or (node.ssa, level, other, node.opcode) == (117, 27, 26, 1),
                          "unexpected reciprocal level alignment")
            if level != n:
                radius = _rescale(clear, radius)
            if other != n:
                erhs = _rescale(rhs, erhs)
            if node.opcode == 0:
                result = radius + erhs
            else:
                product = _product(clear, radius, rhs, erhs) + _switch_l2(n, 2)
                result = _rescale(node.clear, product)
                n -= 1
        else:
            n = level
            prior.require(node.opcode in (2, 4, 5), "unexpected reciprocal operation")
            result = radius + (E if node.opcode == 2 else len(node.rotations) * per_switch_sup)
        # Conservative fixed-point grid prevents denominator growth through squares.
        result = _ceil_units(result) * UNIT
        prior.require(n == node.towers and 2**87 * max(clear + radius, node.clear + result,
                      (clear + radius) * (rhs + erhs) if node.opcode == 1 else 0)
                      < prod(upstream._Q24_MODULI[:23]), "reciprocal tower or centered-wrap budget differs")
        values[node.ssa] = n, node.clear, result
    return values[125][2]


def _context(head, inputs):
    v, w, i, raw, z, t, y = head.caps
    ev, ew, ei = inputs
    # At Q27 -> Q24, h is multiplied before discarding two limbs and dropping
    # one more with rounding. Separate gain/drift (sup) from rounding (L2).
    w_drift = (1 + DRIFT) * ew + DRIFT * w
    product_key, *window_keys, final_key = (site for site in head.switches if site.stage == "Attention")
    prior.require(len(window_keys) == 7 and product_key.site == 126 and final_key.site == 138,
                  "value switch ledger differs")
    raw_error = len(product_key.offsets) * _product(w, w_drift, v, ev)
    raw_error += _routed_l2(product_key.offsets) * (v + ev) * _round_l2()
    raw_error += sum(_routed_l2(site.offsets) * _switch_l2(site.towers, site.degree)
                     for site in (product_key, *window_keys))
    a24, a23 = F(upstream._Q24_SCALE), F(upstream._Q23_SCALE)
    gain = a24**2 / (upstream._Q24_MODULI[-1] * a23)
    prior.require(abs(gain - 1) <= DRIFT, "exact delayed-drop scale drift exceeds budget")
    ez = _rescale(z, raw_error, gain, abs(gain - 1))
    c = F(1.9388229855976111)
    et = _rescale(t, 8 * _product(z, ez, c, E))
    align_i = _rescale(i, ei)  # Q23 -> Q22
    final_switch = _switch_l2(final_key.towers, final_key.degree)
    final = _rescale(y, _product(t, et, i, align_i) + final_switch)
    # Sufficient headroom for the suffix, including the raw intermediate
    # partial windows, alignment intermediates, discarded towers and the
    # final product. The maximum coefficient is at most the all-root sup
    # by the inverse embedding. Bound all these scales by 2^86; check
    # against the smallest basis (Q21) even before division.
    extent = max(8 * raw + raw_error, 8 * (z + ez) * (c + E), t + et, i + align_i,
                 (t + et) * (i + align_i) + final_switch,
                 w + w_drift + _round_l2(), v + ev, y + final)
    prior.require(2**87 * extent < prod(upstream._Q24_MODULI[:21]), "suffix centered-wrap budget exceeded")
    return final


def _project(head, projection, radius):
    clear = head.caps[-1]
    baby_switch = _switch_l2(21, 1)
    giant_switch = _switch_l2(21, 2)
    pre_drop = (projection.encoded_l2 * radius + prior.FEATURES * prior.ROW_NORM * E * clear
                + projection.baby_gain * baby_switch + projection.giant_count * giant_switch)
    baby_extent = clear + radius + (prior.BABIES - 1) * baby_switch
    pre_drop_extent = ((projection.max_weight_sum + prior.FEATURES * E) * baby_extent
                       + projection.giant_count * giant_switch)
    # Bound both heads before summing at Q20; a wide scale bound also covers
    # degree-two intermediate products and the fourfold skip (< 1 in sup).
    prior.require(2**87 * max(baby_extent, 2 * ((1 + DRIFT) * pre_drop_extent + _round_l2()) + 1)
                  < prod(upstream._Q24_MODULI[:20]),
                  "projection centered-wrap budget exceeded")
    return (1 + DRIFT) * pre_drop + DRIFT * projection.weight_l2 * clear + _round_l2()


def cut_sites(replay):
    # V is the same resident input for both heads, but differs after each
    # append. W and I are separately evaluated for each head; I's radius
    # includes its entire ancestry (including W).
    return dict.fromkeys((h.phase, None if ssa == 2 else h.index, ssa, digest)
                         for h in replay.heads for ssa, digest in zip(CUTS, h.cut_digests, strict=True))


def source_cut_sites(replay):
    """Generated input cut identities: three resident V and twelve SSA101/102."""
    return tuple(dict.fromkeys(cut for head in replay.heads for cut in head.input_cuts))


def _snapshot_radius(radius, message):
    if type(radius) is int:
        prior.require(radius >= 0, message)
        return radius
    prior.require(type(radius) is F, message)
    numerator = getattr(radius, "numerator", None)
    denominator = getattr(radius, "denominator", None)
    prior.require(type(numerator) is int and type(denominator) is int
                  and numerator >= 0 and denominator > 0 and gcd(numerator, denominator) == 1, message)
    return F(numerator, denominator)


def _bind_input_radii(replay, entries):
    """Bind conditional claims to a trusted replay before any propagation."""
    expected = {cut: cut for cut in source_cut_sites(replay)}
    radii = {}
    for cut, radius in entries:
        prior.require(type(cut) is InputCut and type(cut.phase) is Phase
                      and type(cut.phase.prefix) is int and type(cut.phase.active_rows) is int
                      and (cut.head is None or type(cut.head) is int)
                      and type(cut.ssa) is int and type(cut.towers) is int
                      and all(type(value) is str for value in
                              (cut.phase.program, cut.phase.source, cut.phase.skip, cut.digest))
                      and cut in expected, "mismatched generated input cut")
        canonical = expected[cut]
        prior.require(canonical not in radii, "duplicate generated input cut")
        radii[canonical] = _snapshot_radius(radius, "input cut sup radii must be exact nonnegative canonical rationals")
    prior.require(radii.keys() == expected.keys(), "missing generated input cut")
    return radii


def conditional_rows(replay, radii):
    """Evaluate a generated what-if; no caller-provided radii are verified."""
    return _conditional_rows(_trusted_replay(replay), radii)


def _conditional_rows(replay, radii):
    expected = cut_sites(replay)
    prior.require(radii.keys() == expected.keys(), "missing or mismatched phase/head/cut radii")
    radii = {site: _snapshot_radius(radii[site], "cut radii must be exact nonnegative canonical rationals")
             for site in expected}
    increments = []
    for left, right in zip(replay.heads[::2], replay.heads[1::2], strict=True):
        total = (prior.ROW_NORM * E + 39 * N / D)  # independently encrypted fourfold skip
        for head, projection in zip((left, right), replay.projections, strict=True):
            inputs = tuple(radii[head.phase, None if ssa == 2 else head.index, ssa, digest]
                           for ssa, digest in zip(CUTS, head.cut_digests, strict=True))
            total += _project(head, projection, _context(head, inputs))
        increments.extend((total / 4,) * left.phase.active_rows)
    return tuple(clear + extra for clear, extra in zip(replay.clear_rows, increments, strict=True))


def reciprocal_rows(replay, switch_sup):
    """Isolate degree-one Q27 switch error; hold resident V and W exact."""
    replay = _trusted_replay(replay)
    switch_sup = _snapshot_radius(switch_sup, "conditional switch sup must be an exact nonnegative canonical rational")
    radii = dict.fromkeys(cut_sites(replay), 0)
    radii.update({(head.phase, head.index, 125, head.cut_digests[-1]): _reciprocal_radius(head, 0, switch_sup)
                  for head in replay.heads})
    return _conditional_rows(replay, radii)


def main():
    replay = generated_replay()
    sites = cut_sites(replay)
    baseline = conditional_rows(replay, dict.fromkeys(sites, 0))
    print("Verified generated clear replay, 4/1/1; no verified encrypted execution bound.")
    print("Conditional row upper bounds (ceil in 1e-12) with exact V, W, I:", list(map(_ceil_units, baseline)))
    print("Conditional Q24 degree-two switch L2 (ceil in 1e-18):",
          -(-_switch_l2(24, 2) // F(1, 10**18)))
    print("Conditional Q21 degree-one switch / rescale L2 (ceil in 1e-12):",
          _ceil_units(_switch_l2(21, 1)), _ceil_units(_round_l2()))
    for names, active in (("V", (2,)), ("W", (103,)), ("I", (125,)), ("common", CUTS)):
        def cost(radius):
            return max(conditional_rows(replay, {site: radius if site[2] in active else 0 for site in sites}))

        cap = prior.floor_cap(cost, UNIT, 10**11, target=upstream.UPSTREAM_L2)
        print(f"Conditional {names} all-root input radius (floor in 1e-12): {cap}; next unit exceeds")
    # A sufficient generic upper bound, not an observed error or lower bound.
    generic_q27 = _routed_l2((0,)) * _switch_l2(27, 1)

    def reciprocal_cost(switch_sup):
        return max(reciprocal_rows(replay, switch_sup))

    cap = prior.floor_cap(reciprocal_cost, UNIT, _ceil_units(generic_q27), target=upstream.UPSTREAM_L2)
    print("Conditional Q27 reciprocal per-switch sup ceiling (floor in 1e-12):", cap)
    print("Generic Q27 per-switch sup / resulting worst row bound (ceil in 1e-12):",
          _ceil_units(generic_q27), _ceil_units(reciprocal_cost(generic_q27)))
    print("Live refusal; missing independently verified evidence:")
    for reason in MISSING_EXECUTION_EVIDENCE:
        print(f"- {reason}")


if __name__ == "__main__":
    main()
