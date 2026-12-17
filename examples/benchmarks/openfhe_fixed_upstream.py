"""CPU discriminator and standalone generated Q54 continuation benchmark.

The packed programs and dense tables use the existing wire serializers.
The clear manifests are experiment-local. Only the legacy sealed manifest
runs through the generated standalone probe roles; K4 quotes are offline.

Replay treats serialized binary64 plaintexts and FP32-folded RoPE as
exact slot values. It excludes CKKS encoding, RNS/scale alignment and
rescale error, noise, resource qualification and execution authentication.

Run as a module to report the generated Q54 → pre64 → MLP composition.
Use --continuation-pre64 to bind the coefficient-bounded tail to its own
manifest version.
The tail consumes the packed residual replay midpoint after the upstream
L2 check; an independent dense ideal residual supplies its reference.
"""

import argparse
import json
import os
from collections import Counter
from dataclasses import dataclass, replace
from enum import Enum
from fractions import Fraction
from functools import partial
from hashlib import blake2b, sha256
from pathlib import Path
import stat
from struct import pack, unpack_from
import sys
from time import monotonic
from types import SimpleNamespace

import numpy as np

from examples.benchmarks import openfhe_post_mlp_42 as tail_control
from examples.benchmarks import openfhe_post_mlp_gain as tail_packed
from examples.benchmarks.openfhe_ckks_continuation import (
    CONTINUATION_LAUNCH_FLOOR,
    GENERATED_PLAN_RSS_BYTES,
    KEY_SPOOL_CACHE_ALLOWANCE,
    ROTATION_CHAINS,
    ROTATION_KEYS,
    TRAINED_LIVE_SCRATCH_FLOOR,
    _encode_report,
    key_spool_quote,
    supervise_ckks_control,
)
from examples.benchmarks.openfhe_fixed_tail import (
    CONTINUATION_RMS_RECORDS,
    REDUCTION_GAIN,
    SILU_RECORDS,
    UPSTREAM_L2,
    _ContinuationTailPlan,
    _coefficient_limit,
    _continuation_tail_plan,
    _fixed_tail_clear,
    _packed_coefficients,
    _packed_rows,
    _q54_exact_ldexp,
    _q54_fourfold,
    _q54_fourfold_rms,
    _q54_fourfold_terminals,
)
from examples.benchmarks.openfhe_fixed_tail_source import (
    CHECKPOINT_TOKENS,
    EPSILON,
    POSITIONS,
    THETA,
    FixedTailSource,
    _bind,
    descriptor_operand_digest,
    enclose_fixed_tail,
)
from examples.benchmarks.openfhe_identity_floor_42 import error_components
from examples.benchmarks.openfhe_packed_schedule import PackedSchedule
from examples.benchmarks.openfhe_post_mlp_42 import STRIDE, WIDTH, _pack
from examples.benchmarks.openfhe_post_mlp_gain import MIXED_PHASES, _records, _terminal_metrics
from examples.benchmarks.openfhe_post_rms_batch import _dot, _down, _up
from examples.benchmarks.openfhe_post_rms_certificate import _outward_float, _sqrt_bounds
from examples.benchmarks.openfhe_post_rms_replacement_control import blocked_chebyshev, chebyshev_seed
from examples.benchmarks.openfhe_post_rms_single_distractor import _add, _mul, _sub
from examples.benchmarks.openfhe_refresh_roles import (
    BLOCK_SCORE_TOWERS,
    BLOCK_VALUE_TOWERS,
    CONTINUATION_ARITHMETIC_SCRATCH,
    REFRESH_RSS_CAP,
    _GENERATED_Q54_DELAYED_ATTENTION_MODE,
    _Q54_CLIENT_SLOT_WORKSPACE,
    _Q54_DIAGNOSTIC_BYTES,
    _Q54_DIAGNOSTIC_RECORD,
    _check_generated_q54_disk,
    _check_q54_mode,
    _check_q54_plan_fd,
    _check_q54_threads,
    _generated_q54_scratch,
    _q54_reply_staging,
    _q54_result_layout,
    _run_generated_q54_roles,
    refresh_memory_quote,
)
from examples.benchmarks.qwen_ckks_backend_residual import SLOTS, TWO_DECODE_SHAPES
from examples.benchmarks.qwen_ckks_qkv import TILE_WIDTH, projection_table
from examples.benchmarks.qwen_ckks_rms_norm import HIDDEN, INPUT_GAIN, normalization_plan, pack_rows
from pllm.deployment.wan import BENCHMARK_WAN
from pllm.runtime.ckks_diagonal_chain import (
    FEATURES,
    MEAN_CENTERED_SCORE_RANGE,
    ROWS,
    _layout,
    _pack_plane,
    dense_projection_diagonals,
    mean_centered_attention_context,
)
from pllm.runtime.ckks_mlp import _dense_tiles
from pllm.runtime.ckks_normalization import SCALED_ENERGY_RANGE
from pllm.runtime.rotary_coefficients import default_rotary_coefficients


# Source profile: continuation_extra_tower_profile and sealed post-MLP entry.
Q, P, SCALE_BITS = 54, 20, 42
RMS_TOWERS, QKV_TOWERS = 45, 44
SCORE_TOWERS, VALUE_TOWERS = BLOCK_SCORE_TOWERS + 18, BLOCK_VALUE_TOWERS + 18
CONTEXT_TOWERS, RESIDUAL_TOWERS = 21, 20
_MANIFEST = b"pllm/ckks-fixed-upstream-clear/v2\0"

# Reuse the installed continuation's wire domains for this CPU candidate.
# The post-MLP-only packed coefficient limit of 5 does not apply upstream.
_WIRE_COEFFICIENT_LIMIT, _WIRE_BIAS_LIMIT = 2, 256
# Existing continuation parser limits, applied here to the Q54 tower path.
_RMS_OPERATIONS, _ATTENTION_OPERATIONS, _LIVE_VALUES = 128, 144, 24
_RMS_LIVE_TOWERS, _ATTENTION_LIVE_TOWERS = 671, 430


class TailProfile(Enum):
    CONTINUATION_PRE64 = b"pllm/ckks-fixed-continuation-pre64-clear/v1\0"


_REFINED_CLEAR = b"pllm/ckks-fixed-continuation-pre64-refined-clear/v1\0"
_REFINED_RMS_CLEAR = b"pllm/ckks-fixed-continuation-pre64-refined-rms-clear/v1\0"
_RESCALED_RMS_CLEAR = b"pllm/ckks-fixed-continuation-pre64-refined-rms-k4-generated-clear/v1\0"
_RESCALED_RMS_DESCRIPTOR_CLEAR = b"pllm/ckks-fixed-continuation-pre64-refined-rms-k4-descriptor-clear/v1\0"
_SEALED_MANIFEST = b"pllm/ckks-fixed-continuation-pre64-sealed/v1\0"
_RESCALED_RMS_SEALED = b"pllm/ckks-fixed-continuation-pre64-refined-rms-k4-generated-sealed/v1\0"
_RESCALED_RMS_DESCRIPTOR_SEALED = b"pllm/ckks-fixed-continuation-pre64-refined-rms-k4-descriptor-sealed/v1\0"
_GENERATED_OPERAND = "98777c568b7c4591dd096cb446e9146ece01736c301dabca8329977e03da3e41"
_CLEAR_PLAN = "b61ff17a2185da3335d0d5cb2d53d4db49a14e5f498b15ab744148b1025cbaf0"
_CLEAR_BYTES = 107_682_786
_RESCALED_RMS_CLEAR_PLAN = "ab05b17a02d86efb4440b2a33d9003d6643bf23c3844fc9c3688db39e357a2ba"
_RESCALED_RMS_CLEAR_BYTES = 107_389_189
_SLOT_BYTES = SLOTS * 8
_PROVIDER_PIN = (107_584_483, "836067fefa4c713233e7346f6355bb7aaaa4cdd083cf85dcbb0fb8cef1c51cdd",
                 "0b079e8b008ff3a3289c922c165916d94560c9c18ce4a927d5e26e9f288aac9e")
_RESCALED_RMS_PROVIDER_PIN = (107_290_886, "3081d61d21e1a61e657fb7646b489f9f95eb3c4031f668ec5c1505846174efea",
                              "5fbca9e65fca10b78efd2cd6ab5c5c297c99cd5a74065704300edfac809e965c")
_COMPACT48_PROVIDER_PIN = (107_290_886, "a38ef363f267716891758fd3497e507f62f0540ac08c2c54c1e5abf9321766d0",
                           "dec0b8c56ca0b4ab513f76d25669e9dc29ba1661fdfa49882d8a23bb45e80359")
# Operation count, packed bytes, and input SSA slots for input RMS and attention.
_K4_PACKED_GEOMETRY = ((102, 721_598, 1), (143, 164_972, 3))
# The descriptor profile shares K4 geometry, but has its own manifest and no generated content pins.
_DESCRIPTOR_K4_CLEAR_BYTES = (
    _RESCALED_RMS_CLEAR_BYTES - len(_RESCALED_RMS_CLEAR) + len(_RESCALED_RMS_DESCRIPTOR_CLEAR)
)
_DESCRIPTOR_K4_PROVIDER_BYTES = (
    _DESCRIPTOR_K4_CLEAR_BYTES - len(_RESCALED_RMS_DESCRIPTOR_CLEAR) + len(_RESCALED_RMS_DESCRIPTOR_SEALED)
    - len(TWO_DECODE_SHAPES) * _SLOT_BYTES
)
_DESCRIPTOR_K4_FIXTURE_BYTES = 2 * len(TWO_DECODE_SHAPES) * _SLOT_BYTES
_K4_TAIL_RMS_BYTES, _K4_TAIL_SUFFIX_BYTES = 983_908, 688_294
_CLIENT_PIN = (196_608, "98b0a0c200a8301320b6ac490215ce45548935d1f546d494f997a92df9038745",
               "ca44d0ca9cafeda3534c892b443357d6c311cab241dd7d460958f3e89e56d53c")
_FRESH_TAIL_MANIFEST = b"pllm/ckks-generated-q54-fresh-tail/v1\0"
_CONTINUATION_TAIL = "376f8dc4d6da057686c08ddacabb302d0c89cd503c28cc7f804a14e4653c4fae"
_FRESH_TAIL_PLAN_PIN = (3_640_120, "df75ae8fb535cffd775b2a9004effb709a8c305e7d2633f8ecedf58d3ee40fca",
                        "2de60cd494acd9b6000cc385f27a12ff56d1a7443996d431c2678f383beb1816")
_FRESH_TAIL_FIXTURE_PIN = (98_304, "9c05309947b9e8289f2f3e55da02ba37e261fc99adbccf704eb5225015846afe",
                           "6a2cf370a25648b0971f369230a03cb3e5d2b79367aa6f4bbd7633473c0b8598")
_FRESH_TAIL_EXTRA_WORKSPACE = 256 << 10
_Q54_DIAGNOSTIC_REPORT_WORKSPACE = 8 << 10


@dataclass(frozen=True)
class _Candidate:
    wire: bytes
    phases: list
    output: bytes
    embeddings: np.ndarray
    quotes: list[dict]
    tail_plan: _ContinuationTailPlan | None
    tail_ownership: dict | None


def _audit_packed_wire(program, label):
    records, end = _records(program, 0, unpack_from("<H", program)[0])
    if end != len(program):
        raise ValueError("fixed upstream packed program length differs")
    _packed_coefficients(records, _WIRE_COEFFICIENT_LIMIT, label)
    return records


def _ordered_packed_records(records, input_count, order):
    original = range(input_count, input_count + len(records))
    if order is None:
        return zip(original, records, strict=True)
    if len(order) != len(records) or set(order) != set(original) or order[-1] != original[-1]:
        raise ValueError("invalid packed execution permutation")
    remap = {i: i for i in range(input_count)}
    ordered = []
    for ssa in order:
        record = records[ssa - input_count]
        op, left, rhs = unpack_from("<HHH", record)
        if left not in remap or (op in (0, 1) and rhs not in remap):
            raise ValueError("packed execution dependency is not available")
        ordered.append((ssa, pack("<HHH", op, remap[left], remap[rhs] if op in (0, 1) else rhs) + record[6:]))
        remap[ssa] = len(remap)
    return ordered


def _packed_admission(
    program, label, inputs, terminal, *, operation_cap, tower_cap, retained_values=0, retained_inputs=(),
    value_schedule=None, execution_order=None, external_towers=0,
):
    """Quote serialized SSA with the parser's reservation and last-use rules."""
    records = _audit_packed_wire(program, label)
    if not 0 < len(records) <= operation_cap:
        raise ValueError(f"{label} packed operation limit exceeded")
    if execution_order is not None:
        _check_delayed_value_order(program, execution_order)
        if value_schedule != {step.ssa: step for step in _delayed_value_schedule(program)}:
            raise ValueError("generated Q54 delayed value state or reduction order differs")
        if (inputs != (SCORE_TOWERS, SCORE_TOWERS, VALUE_TOWERS) or terminal != CONTEXT_TOWERS
                or retained_inputs != (1, 2) or retained_values != 2
                or external_towers not in (SCORE_TOWERS, RESIDUAL_TOWERS)
                or tower_cap != _ATTENTION_LIVE_TOWERS):
            raise ValueError("generated Q54 delayed value coowners differ")
    elif external_towers:
        raise ValueError("external towers require delayed value execution order")
    towers, operands, rotations, temporary = list(inputs), [], set(), []
    for ssa, record in _ordered_packed_records(records, len(inputs), execution_order):
        step = None if value_schedule is None else value_schedule.get(ssa)
        op, left, rhs = unpack_from("<HHH", record)
        deps = (left, rhs) if op in (0, 1) else (left,)
        if op > 6 or max(deps) >= len(towers) or (op not in (0, 1, 5) and rhs):
            raise ValueError(f"{label} invalid packed operand")
        if op == 5:
            if not 0 < rhs < SLOTS or any(key not in ROTATION_KEYS for key in ROTATION_CHAINS.get(rhs, (rhs,))):
                raise ValueError(f"{label} packed rotation needs another key")
            rotations.add(rhs)
        level = min(towers[i] for i in deps) - (op in (1, 3))
        if step is not None:
            if op == 1 and tuple(towers[i] for i in deps) != (27, 24):
                raise ValueError("generated Q54 delayed value product inputs differ")
            level = len(step.output.q)
        if level < 2:
            raise ValueError(f"{label} packed plan exhausts the entry basis")
        towers.append(level)
        operands.append(deps)
        if step is not None:
            temporary.append(len(step.before_reduce.q) - level)
        else:
            # Charge the unreduced result before retiring either operand.
            temporary.append(int(execution_order is not None and op in (1, 3)))
    uses = Counter(i for deps in operands for i in deps)
    if towers[-1] != terminal or any(not uses[i] for i in range(len(towers) - 1)):
        raise ValueError(f"{label} packed terminal or operand use differs")
    uses.update(retained_inputs)

    live, live_towers = len(inputs) + retained_values, sum(inputs) + external_towers
    peak, peak_towers, peak_after_drop = live, live_towers, live_towers
    for level, deps, extra in zip(towers[len(inputs):], operands, temporary, strict=True):
        live += 1
        live_towers += level
        peak_after_drop = max(peak_after_drop, live_towers)
        peak, peak_towers = max(peak, live), max(peak_towers, live_towers + extra)
        for i in deps:
            uses[i] -= 1
            if uses[i] == 0:
                live -= 1
                live_towers -= towers[i]
    if peak > _LIVE_VALUES or peak_towers > tower_cap:
        raise ValueError(f"{label} packed liveness {peak}/{_LIVE_VALUES} values, {peak_towers}/{tower_cap} towers")
    return {
        "sha256": sha256(program).hexdigest(), "operations": len(records), "operation_cap": operation_cap,
        "live_values": peak, "live_value_cap": _LIVE_VALUES, "live_towers": peak_towers, "live_tower_cap": tower_cap,
        "input_towers": list(inputs), "output_towers": terminal,
        "plan_bytes": len(program), "logical_rotations": sorted(rotations),
        **({"live_towers_after_drop": peak_after_drop} if execution_order is not None else {}),
    }


def _audit_qkv_wire(table, rows):
    coefficients = np.frombuffer(table, dtype="<f8")
    bias_start = 2 * TILE_WIDTH**2 * rows
    if len(coefficients) != bias_start + 2 * SLOTS:
        raise ValueError("fixed upstream QKV table length differs")
    _coefficient_limit(coefficients[:bias_start], _WIRE_COEFFICIENT_LIMIT, "Q54 QKV")
    _coefficient_limit(coefficients[bias_start:], _WIRE_BIAS_LIMIT, "Q54 QKV bias")


def generated_control():
    """Same asymmetric seed-642 operands as the fixed ideal tail control."""
    rng = np.random.default_rng(642)

    def signed(shape, divisor):
        values = rng.integers(1, 17, shape) * rng.choice((-1, 1), shape)
        return (values / divisor).astype(np.float32)

    operands = (
        signed((6, HIDDEN), 1024), 1 + signed(HIDDEN, 128),
        ((signed((WIDTH, HIDDEN), 512), signed(WIDTH, 128)),
         (signed((FEATURES, HIDDEN), 512), signed(FEATURES, 128)),
         (signed((FEATURES, HIDDEN), 1024), signed(FEATURES, 256))),
        signed((WIDTH, WIDTH), 8192), 1 + signed(WIDTH, 128),
        tuple(signed((WIDTH, WIDTH), 512) for _ in range(3)), EPSILON, THETA,
    )
    binding = FixedTailSource(CHECKPOINT_TOKENS, POSITIONS, tuple((p, r) for r, p in TWO_DECODE_SHAPES),
                              descriptor_operand_digest(operands))
    return operands, binding, operands[0][:, :WIDTH].copy()


def _refined_input_inverse(a, t, *, rms_rescale=1):
    # Degree 24 on the original input-energy domain. The blocked form
    # preserves the 54 -> 45 tower path without a Newton step.
    coefficients, _ = chebyshev_seed(SCALED_ENERGY_RANGE, tail_target=1e-12)
    return blocked_chebyshev(a, t, coefficients, output_gain=rms_rescale,
                             coefficient_limit=_WIRE_COEFFICIENT_LIMIT)


def _phase_metadata(ordinal, rows, prefix):
    start = prefix - rows
    fields = (ordinal, rows, prefix, start, *POSITIONS[start:prefix], RMS_TOWERS, QKV_TOWERS,
              SCORE_TOWERS, VALUE_TOWERS, CONTEXT_TOWERS, RESIDUAL_TOWERS)
    return pack(f"<{len(fields)}H", *fields)


def _validate_rms_rescale(rms_rescale):
    if type(rms_rescale) is not int or rms_rescale not in (1, 4):
        raise ValueError("unsupported Q54 RMS rescale")


def _candidate(staged, binding, skip, *, tail_profile=None, check_work=None, refined=False, refined_rms=False,
               rms_rescale=1, descriptor_k4=False):
    _validate_rms_rescale(rms_rescale)
    rescaled = rms_rescale == 4
    if descriptor_k4 and not rescaled:
        raise ValueError("Q54 descriptor K4 requires RMS rescale 4")
    if rescaled and not (refined_rms and refined and tail_profile is TailProfile.CONTINUATION_PRE64):
        raise ValueError("Q54 RMS rescale requires combined refined PRE64")
    if refined_rms and not refined:
        raise ValueError("refined input RMS requires refined attention")
    if tail_profile is not None and tail_profile is not TailProfile.CONTINUATION_PRE64:
        raise ValueError("unknown fixed upstream tail profile")
    embeddings, gamma, projections, output, post_gamma, mlp_weights = _bind(staged, binding)
    if rescaled and not descriptor_k4 and binding.sha256 != _GENERATED_OPERAND:
        raise ValueError("Q54 RMS rescale requires generated composition operands")
    if type(skip) is not np.ndarray or skip.dtype != np.float32 or skip.shape != (len(POSITIONS), WIDTH):
        raise ValueError("fixed upstream skip shape or dtype differs")
    skip = np.array(skip, dtype="<f8", order="C", copy=True)
    if not np.array_equal(skip, embeddings[:, :WIDTH]):
        raise ValueError("independent skip differs from bound residual operand")
    cosine, sine = default_rotary_coefficients(np.array(POSITIONS), FEATURES, THETA)
    cosine, sine = cosine[0, 0].astype(np.float64), sine[0, 0].astype(np.float64)
    output_table = dense_projection_diagonals(output).astype("<f8").tobytes()
    _coefficient_limit(np.frombuffer(output_table, dtype="<f8"), _WIRE_COEFFICIENT_LIMIT, "Q54 O")
    manifest = _MANIFEST if tail_profile is None else tail_profile.value
    if refined:
        if tail_profile is not TailProfile.CONTINUATION_PRE64:
            raise ValueError("refined attention requires PRE64 clear replay")
        manifest = _REFINED_RMS_CLEAR if refined_rms else _REFINED_CLEAR
    if rescaled:
        manifest = _RESCALED_RMS_DESCRIPTOR_CLEAR if descriptor_k4 else _RESCALED_RMS_CLEAR
    inverse_root = None
    if refined_rms:
        inverse_root = partial(_refined_input_inverse, rms_rescale=4) if rescaled else _refined_input_inverse
    parts = [manifest, pack("<4H", Q, P, SCALE_BITS, 0), bytes.fromhex(binding.sha256)]
    phases, quotes = [], []
    for ordinal, (rows, prefix) in enumerate(TWO_DECODE_SHAPES):
        if check_work is not None:
            check_work()
        start = prefix - rows
        active = slice(start, prefix)
        norm = normalization_plan(gamma, EPSILON, rows, input_towers=Q, rotation_keys=ROTATION_KEYS,
                                  early_reductions=True, inverse_root=inverse_root, inverse_gain=rms_rescale)
        rms_quote = _packed_admission(norm, "Q54 RMS", (Q,), RMS_TOWERS,
                                      operation_cap=_RMS_OPERATIONS, tower_cap=_RMS_LIVE_TOWERS)
        # Widen FP32 RoPE before folding, as qkv_plan does. The resulting
        # coefficients remain binary64 through packing and the wire audit.
        table = projection_table(projections, cosine[active], sine[active], attention_layout=True)
        _audit_qkv_wire(table, rows)
        attention = PackedSchedule(SLOTS, SCORE_TOWERS, value_towers=VALUE_TOWERS)
        context = mean_centered_attention_context(attention, 0, 1, 2, ordinal=ordinal, shapes=TWO_DECODE_SHAPES,
                                                  refined=refined)
        program = attention.encode(context, output_towers=CONTEXT_TOWERS, early_reductions=True)
        # The parser reserves outer value slots but does not charge their
        # towers, or caller-held K/V aliases, to this plan's tower limit.
        attention_quote = _packed_admission(
            program, "Q54 attention", (SCORE_TOWERS, SCORE_TOWERS, VALUE_TOWERS), CONTEXT_TOWERS,
            operation_cap=_ATTENTION_OPERATIONS, tower_cap=_ATTENTION_LIVE_TOWERS, retained_values=2,
        )
        residual = _pack(skip[active]).astype("<f8", copy=False).tobytes()
        phases.append((pack_rows(embeddings[active]), norm, table, program, residual))
        parts.extend((_phase_metadata(ordinal, rows, prefix), norm, table, program, residual))
        quotes.append({"prefix": prefix, "rows": rows, "rms_bytes": len(norm), "qkv_bytes": len(table),
                        "input_norm": rms_quote, "attention": attention_quote, "skip_bytes": len(residual)})
    parts.append(output_table)
    tail_plan = tail_ownership = None
    if tail_profile is not None:
        if check_work is not None:
            check_work()
        tail_plan = _continuation_tail_plan(post_gamma, mlp_weights)
        tail_ownership = _tail_ownership_model(tail_plan, quotes)
        parts.append(tail_plan.wire())
    return _Candidate(b"".join(parts), phases, output_table, embeddings, quotes, tail_plan, tail_ownership)


def serialize_candidate(staged, binding, skip, *, tail_profile=None):
    """Serialize upstream, optionally with a separately versioned three-phase tail after O."""
    return _candidate(staged, binding, skip, tail_profile=tail_profile).wire


def _point(value):
    return value, value


def _zero(box):
    return (box[0] == 0) & (box[1] == 0)


def _plus(a, b):
    # Keep structurally inactive lanes exact instead of widening 0 + 0.
    return tuple(np.where(_zero(a), y, np.where(_zero(b), x, z))
                 for x, y, z in zip(a, b, _add(a, b), strict=True))


def _times(a, b):
    return tuple(np.where(_zero(a) | _zero(b), 0, v) for v in _mul(a, b))


def _roll_box(box, step):
    return tuple(np.roll(v, -step) for v in box)


def _interval_step(values, op, left, rhs, record, *, rotations=None):
    a = values[left]
    if op in (0, 1):
        return (_plus if op == 0 else _times)(a, values[rhs])
    if op in (2, 3, 6):
        coefficient = _point(np.frombuffer(record, dtype="<f8", offset=6))
        return (_times if op == 3 else _plus)(a, coefficient)
    if op == 4:
        return -a[1], -a[0]
    if op == 5:
        for rotation in (rhs,) if rotations is None else rotations:
            a = _roll_box(a, rotation)
        return a
    raise ValueError("fixed upstream packed opcode differs")


def _extent(box):
    return float(np.min(box[0])), float(np.max(box[1]))


VALUE_SUFFIX = (
    (1, 103, 2), (5, 126, 4), (0, 126, 127), (5, 128, 4), (5, 129, 4),
    (0, 128, 130), (5, 131, 16), (0, 131, 132),
    (0, 133, 133), (0, 134, 134), (0, 135, 135), (3, 136, 0), (1, 137, 125),
)
_EARLY_VALUE_STEPS = (
    (0, 126, 126), (0, 127, 127), (0, 128, 128), (5, 129, 4), (0, 129, 130),
    (5, 131, 4), (5, 132, 4), (0, 131, 133), (5, 134, 16), (0, 134, 135),
)


def _check_value_suffix(records):
    if (tuple(unpack_from("<HHH", record) for record in records[123:]) != VALUE_SUFFIX
            or len(records[134]) != 6 + 8 * SLOTS
            or not np.all(np.frombuffer(records[134], "<f8", offset=6) == 1.9388229855976111)):
        raise ValueError("generated Q54 value suffix differs")


def _early_value_records(records):
    _check_value_suffix(records)
    return (*records[:124], *(pack("<HHH", *step) for step in _EARLY_VALUE_STEPS), *records[134:])


def _early_value_program(data):
    inputs = (SCORE_TOWERS, SCORE_TOWERS, VALUE_TOWERS)
    records = _early_value_records(_audit_packed_wire(data, "Q54 original value"))
    rewritten = data[:2] + b"".join(records)
    for retained_inputs, tower_cap in (((), _ATTENTION_LIVE_TOWERS),
                                       ((1, 2), _ATTENTION_LIVE_TOWERS + SCORE_TOWERS + VALUE_TOWERS)):
        admit = dict(operation_cap=_ATTENTION_OPERATIONS, tower_cap=tower_cap, retained_values=2,
                     retained_inputs=retained_inputs)
        original = _packed_admission(data, "Q54 original value", inputs, CONTEXT_TOWERS, **admit)
        updated = _packed_admission(rewritten, "Q54 early value", inputs, CONTEXT_TOWERS, **admit)
        for key in ("operations", "live_values", "live_towers", "plan_bytes", "logical_rotations"):
            if updated[key] != original[key]:
                raise ValueError(f"generated Q54 early value changed {key}")
    return rewritten


# Ordered modulus values from b59e1f29 SinglePrimeModuliGen (native64,
# N=131072, FLEXIBLEAUTO, 54 Q, 60/42 bits). The public parser fixture
# independently pins this ordered Q prefix as part of its Q+P basis.
_Q24_MODULI = (
    1152921504606584833, 4398313635841, 4398216380417, 4398299742209,
    4398280081409, 4398294761473, 4398284800001, 4398287159297,
    4398222671873, 4398272741377, 4398223196161, 4398268284929,
    4398241284097, 4398254129153, 4398242856961, 4398265925633,
    4398245216257, 4398261993473, 4398225031169, 4398250721281,
    4398235779073, 4398249934849, 4398226341889, 4398239711233,
)
_Q24_SCALE = float.fromhex("0x1.0002d99f18ca4p+42")
_Q23_SCALE = float.fromhex("0x1.0002d23e318afp+42")
_DELAYED_VALUE_ORDER = (*range(3, 34), 46, 47, *range(34, 46), *range(48, 139))
_DELAYED_VALUE_PROGRAMS = (
    "8f58bb312c4f6850675863858c94e34d6251ea726af8f322346bc93224db9f9b",
    "475cfb5c3f34b3b2de2f1c5140de41836454b9f3d1dedb4f537d6b3b3576cce9",
    "417002ea0c7fa498e580834883493041cd542c25b99551067c5b399b3049783e",
)
# CPU-only refined attention uses the serialized order. Its seven quadratic
# factors need no peak-shaving permutation. The value window moves by 3 SSAs.
_REFINED_ORDER = tuple(range(3, 146))
_REFINED_PROGRAMS = (
    "8173c021cd8e30a1216f9baddb27d660264633af5d59c8df5779402215be2720",
    "1ae0e2cda2b0ed49bf9a86f4edd228a150f69dbee1ec99d290b640b5d6e5ebee",
    "d7384e9caa3d8f25f56abd184f25297221c385ed7ad9a9b28826613e5b45b8d8",
)


@dataclass(frozen=True)
class _ValueState:
    q: tuple[int, ...]
    degree: int
    scale: float
    components: int = 2


@dataclass(frozen=True)
class _ValueStep:
    ssa: int
    rotations: tuple[int, ...]
    before_reduce: _ValueState
    reduce_after: bool
    reduced_scale: float | None
    output: _ValueState


def _delayed_value_schedule(data):
    records = _audit_packed_wire(data, "Q54 delayed value")
    if sha256(data).hexdigest() in _REFINED_PROGRAMS:
        start = 129
    else:
        _check_value_suffix(records)
        start = 126
    if ROTATION_CHAINS.get(16) != (4, 4, 4, 4):
        raise ValueError("generated Q54 delayed value rotation chain differs")
    # Only the relinearized product through the first window sum changes.
    # The source alignment at the product already targets the nominal Q24 scale.
    states = {}
    for ssa in range(start, start + 8):
        op, left, rhs = unpack_from("<HHH", records[ssa - 3])
        if op == 1:
            state = _ValueState(_Q24_MODULI, 2, _Q24_SCALE * _Q24_SCALE)
        else:
            state = states[left].output
            if op == 0 and state != states[rhs].output:
                raise ValueError("generated Q54 delayed value add state differs")
        rotations = ROTATION_CHAINS.get(rhs, (rhs,)) if op == 5 else ()
        reduce_after = ssa == start + 7
        output = state
        reduced = None
        if reduce_after:
            reduced = state.scale / state.q[-1]
            if abs(reduced / _Q23_SCALE - 1) >= 1e-12:
                raise ValueError("generated Q54 delayed value rescale drift")
            output = _ValueState(state.q[:-1], state.degree - 1, _Q23_SCALE)
        states[ssa] = _ValueStep(ssa, rotations, state, reduce_after, reduced, output)
    return tuple(states.values())


def _check_delayed_value_schedule(data, schedule):
    if schedule != _delayed_value_schedule(data):
        raise ValueError("generated Q54 delayed value state or reduction order differs")
    return {step.ssa: step for step in schedule}


def _check_delayed_value_order(data, order):
    digest = sha256(data).hexdigest()
    if digest in _REFINED_PROGRAMS:
        expected = _REFINED_ORDER
    elif digest in _DELAYED_VALUE_PROGRAMS:
        expected = _DELAYED_VALUE_ORDER
    else:
        raise ValueError("generated Q54 delayed value program pin differs")
    if order != expected:
        raise ValueError("generated Q54 delayed value execution order differs")


def _program(data, inputs, towers, terminal, *, rows, prefix=None, value_schedule=None, execution_order=None):
    records, end = _records(data, 0, unpack_from("<H", data)[0])
    if end != len(data):
        raise ValueError("fixed upstream packed program length differs")
    if value_schedule is not None:
        _check_delayed_value_order(data, execution_order)
        value_schedule = _check_delayed_value_schedule(data, value_schedule)
    elif execution_order is not None:
        raise ValueError("generated Q54 delayed value execution needs the state schedule")
    values, levels = list(inputs), list(towers)
    active = np.tile(_layout(rows, prefix)[1].ravel(), SLOTS // STRIDE) if prefix is not None else None
    centered, denominators = None, []
    rms_coordinate = None
    mean = None
    for ssa, record in _ordered_packed_records(records, len(inputs), execution_order):
        step = None if value_schedule is None else value_schedule.get(ssa)
        op, left, rhs = unpack_from("<HHH", record)
        a = values[left]
        level = levels[left]
        result = _interval_step(values, op, left, rhs, record, rotations=None if step is None else step.rotations)
        if op in (0, 1):
            level = min(level, levels[rhs]) - (op == 1)
            if active is not None and centered is None and op == 0 and rhs == mean:
                centered = _extent(tuple(v[active] for v in result))
                if not np.all(_zero(result)[~active]):
                    raise ValueError("nonzero inactive centered score lanes")
                lower, upper = MEAN_CENTERED_SCORE_RANGE
                if not lower <= 16 * centered[0] <= 16 * centered[1] <= upper:
                    return None, centered, denominators
        elif op in (2, 3, 6):
            level -= op == 3
            if active is not None and op == 3 and mean is None:
                mean = len(values)
            if active is None and op == 6 and rms_coordinate is None:
                rms_coordinate = _extent(tuple(v[:rows] for v in result))
                if not -1 <= rms_coordinate[0] <= rms_coordinate[1] <= 1:
                    return None, rms_coordinate, denominators
        elif op == 4:
            if active is not None:
                denominators.append(_extent(tuple(v.reshape(-1, STRIDE)[:, :rows] for v in a)))
                lo, hi = denominators[-1]
                if not 0 < lo <= hi < np.inf:
                    return None, centered, denominators
        values.append(result)
        levels.append(level if step is None else len(step.output.q))
    if (levels[-1] != terminal or (active is None and rms_coordinate is None)
            or (active is not None and (centered is None or len(denominators) != 3))):
        raise ValueError("fixed upstream packed levels or reciprocal stages differ")
    return values[-1], centered if active is not None else rms_coordinate, denominators


def _dense_weights(diagonals, rows, cols, width, tile):
    # Invert the shared dense table's BSGS indexing for only consumed lanes.
    output = np.asarray(rows)[:, None]
    step = (np.arange(cols) - output) % width
    return diagonals[step, (output + step // 8 * 8) % tile]


def _qkv(table, normalized, rows):
    values = np.frombuffer(table, dtype="<f8")
    diags = values[:2 * TILE_WIDTH**2 * rows].reshape(2, TILE_WIDTH, TILE_WIDTH, rows)
    biases = values[-2 * SLOTS:].reshape(2, TILE_WIDTH, ROWS)
    lanes = TILE_WIDTH // (2 * FEATURES)
    features = np.arange(FEATURES) * lanes
    outputs = []
    for tile, channels in ((0, features), (0, features + 1), (1, features), (1, features + 1)):
        outputs.append(np.stack([
            _dot(*(v.reshape(TILE_WIDTH, ROWS)[:HIDDEN, row][None] for v in normalized),
                 _dense_weights(diags[tile, :, :, row], channels, HIDDEN, TILE_WIDTH, TILE_WIDTH),
                 biases[tile, channels, row])
            for row in range(rows)
        ]).squeeze(2).transpose(1, 0, 2))
    return outputs


def _repack(box, rows, prefix, *, query, gain):
    # Equivalent slot map to repack_attention_operand. K/V are appended
    # only in new absolute positions; V level-aligns before its mask.
    _, mask = _layout(rows, prefix)
    tokens = (np.arange(STRIDE // ROWS)[:, None] + np.arange(ROWS)) % (STRIDE // ROWS)
    if query:
        slots = tuple(np.where(mask, np.pad(v.T, ((0, 0), (0, ROWS - rows)))[:, None, :], 0) for v in box)
    else:
        slots = tuple(np.pad(v.T, ((0, 0), (prefix - rows, STRIDE // ROWS - prefix)))[:, tokens] for v in box)
    return _times(tuple(np.array(_pack_plane(v, SLOTS)) for v in slots), _point(gain))


def _energy(embeddings):
    return tuple(sum(Fraction(float(x))**2 for x in row) * INPUT_GAIN**2 / HIDDEN
                 + Fraction(EPSILON) * INPUT_GAIN**2 for row in embeddings)


def _row_deficits(candidate, ideal, prefix, rows):
    ideal_box = tuple(_packed_rows(getattr(ideal, field), rows) for field in ("ideal_lower", "ideal_upper"))
    packed = tuple(_packed_rows(v, rows) for v in candidate)
    result = []
    for position, (low, high) in enumerate(zip(*_sub(packed, ideal_box), strict=True), prefix - rows):
        nearest = np.maximum(0, np.maximum(low, -high))
        farthest = np.maximum(np.abs(low), np.abs(high))
        lower, upper = (_sqrt_bounds(sum(Fraction(float(x))**2 for x in extreme))[side]
                        for side, extreme in enumerate((nearest, farthest)))
        result.append({"position": position, "l2_lower": _outward_float(lower, -1),
                       "l2_upper": _outward_float(upper, 1),
                       "remaining_slack": _outward_float(UPSTREAM_L2 - upper, -1)})
    return result


def discriminate(staged, binding, skip, serialized):
    """Return the first domain refusal or a deterministic residual bound."""
    report, _ = _replay_candidate(staged, binding, serialized, _candidate(staged, binding, skip))
    return report


def _replay_candidate(staged, binding, serialized, candidate, *, fourfold=False, early_value=False,
                      delayed_value=False, generated_limits=True, ideal=None, check_work=None, context_cuts=None,
                      descriptor_k4=False):
    # The execution-error observers bind _program to this frame and its live K/V.
    if type(serialized) is not bytes or serialized != candidate.wire:
        raise ValueError("fixed upstream profile, position, append or operand binding differs")
    digest = sha256(candidate.wire).hexdigest()
    manifest = next((tag for tag in (_REFINED_CLEAR, _REFINED_RMS_CLEAR, _RESCALED_RMS_CLEAR,
                                     _RESCALED_RMS_DESCRIPTOR_CLEAR)
                     if serialized.startswith(tag)), None)
    refined = manifest is not None
    descriptor_manifest = manifest == _RESCALED_RMS_DESCRIPTOR_CLEAR
    if descriptor_manifest != descriptor_k4 or (descriptor_k4 and generated_limits):
        raise ValueError("Q54 descriptor K4 manifest requires the explicit descriptor clear profile")
    if context_cuts is not None and (manifest not in (_REFINED_RMS_CLEAR, _RESCALED_RMS_DESCRIPTOR_CLEAR)
                                     or not delayed_value or generated_limits):
        raise ValueError("Q54 semantic cuts require combined refined delayed replay")
    if manifest == _RESCALED_RMS_CLEAR:
        if not generated_limits or early_value:
            raise ValueError("Q54 RMS rescale requires generated clear replay")
        if (digest != _RESCALED_RMS_CLEAR_PLAN or candidate.tail_plan is None
                or binding.sha256 != _GENERATED_OPERAND or descriptor_operand_digest(staged) != _GENERATED_OPERAND):
            raise ValueError("generated Q54 RMS rescale candidate binding differs")
        _bind_refined_semantic_wire(staged, binding, candidate, check_work, manifest=_RESCALED_RMS_CLEAR)
    elif not generated_limits:
        manifest = manifest or TailProfile.CONTINUATION_PRE64.value
        header = manifest + pack("<4H", Q, P, SCALE_BITS, 0) + bytes.fromhex(binding.sha256)
        if (not fourfold or early_value or candidate.tail_plan is None or not serialized.startswith(header)
                or not serialized.endswith(candidate.tail_plan.wire())):
            raise ValueError("Q54 trained clear replay requires the bound PRE64 candidate")
        if descriptor_k4:
            _bind_refined_semantic_wire(staged, binding, candidate, check_work, manifest=manifest)
    elif refined:
        raise ValueError("refined attention requires trained-style clear replay")
    elif early_value and (not fourfold or digest != _CLEAR_PLAN):
        raise ValueError("generated Q54 early value requires the pinned fourfold clear candidate")
    elif delayed_value and (early_value or not fourfold or digest != _CLEAR_PLAN):
        raise ValueError("generated Q54 delayed value requires the pinned fourfold clear candidate")
    phases, output, embeddings, quotes = candidate.phases, candidate.output, candidate.embeddings, candidate.quotes
    report = {"sha256": digest, "serialized_bytes": len(candidate.wire), "phases": quotes,
              "input_towers": Q, "special_towers": P, "scale_bits": SCALE_BITS, "bootstrap": False,
              "tower_path": (Q, RMS_TOWERS, QKV_TOWERS, (SCORE_TOWERS, VALUE_TOWERS),
                             CONTEXT_TOWERS, RESIDUAL_TOWERS),
              "scope": "deterministic clear slots only; CKKS slack and resource/owner qualification unclaimed"}
    energies = _energy(embeddings)
    report["scaled_energy"] = [(_outward_float(v, -1), _outward_float(v, 1)) for v in energies]
    outside = [pos for pos, v in enumerate(energies) if not SCALED_ENERGY_RANGE[0] <= v <= SCALED_ENERGY_RANGE[1]]
    if outside:
        return dict(report, status="input-energy-refusal", positions=outside), ()
    if ideal is None:
        ideal = enclose_fixed_tail(staged, binding)
    output = np.frombuffer(output, dtype="<f8").reshape(2, FEATURES, WIDTH)
    if fourfold:
        output = (_q54_fourfold(output, 2**-12, "O") if generated_limits
                  else _q54_exact_ldexp(output, 2, "O"))
    cache, resident_prefix, deficits = None, 0, []
    residual_boxes = []
    for ordinal, ((rows, prefix), parts) in enumerate(zip(TWO_DECODE_SHAPES, phases, strict=True)):
        if check_work is not None:
            check_work()
        if resident_prefix != prefix - rows:
            raise ValueError("stale fixed upstream resident KV")
        source, norm, table, attention, residual = parts
        replay_state = {}
        if early_value:
            attention = _early_value_program(attention)
        if delayed_value or refined:
            pins = _REFINED_PROGRAMS if refined else _DELAYED_VALUE_PROGRAMS
            if sha256(attention).hexdigest() != pins[ordinal]:
                raise ValueError("generated Q54 delayed value phase program pin differs")
        if delayed_value:
            order = _REFINED_ORDER if refined else _DELAYED_VALUE_ORDER
            schedule = _delayed_value_schedule(attention)
            replay_state.update(value_schedule=schedule, execution_order=order)
            # Borrowed K/V remain live for both heads. Each head has one
            # distinct caller-owned tile; physical scratch is separate.
            quotes[ordinal]["delayed_value_logical_attention"] = tuple(
                _packed_admission(
                    attention, "Q54 delayed value", (SCORE_TOWERS, SCORE_TOWERS, VALUE_TOWERS), CONTEXT_TOWERS,
                    operation_cap=_ATTENTION_OPERATIONS, tower_cap=_ATTENTION_LIVE_TOWERS, retained_values=2,
                    retained_inputs=(1, 2), external_towers=external_towers,
                    value_schedule={step.ssa: step for step in schedule}, execution_order=order,
                )
                for external_towers in (SCORE_TOWERS, RESIDUAL_TOWERS)
            )
        normalized, rms_coordinate, _ = _program(norm, (_point(source),), (Q,), RMS_TOWERS, rows=rows)
        if normalized is None:
            return dict(report, status="rms-coordinate-unresolved", phase=ordinal, coordinate=rms_coordinate), ()
        if any(np.any(v.reshape(-1, ROWS)[HIDDEN:]) or np.any(v.reshape(-1, ROWS)[:, rows:])
               for v in normalized):
            raise ValueError("nonzero inactive normalized lanes")
        queries = _qkv(table, normalized, rows)
        k = _repack(queries[2], rows, prefix, query=False, gain=1 / 8)
        v = _repack(queries[3], rows, prefix, query=False, gain=1)
        if cache is not None:
            k, v = _plus(cache[0], k), _plus(cache[1], v)
        cache, resident_prefix = (k, v), prefix
        totals = _point(np.zeros((rows, WIDTH)))
        checks = []
        for head in range(2):
            q = _repack(queries[head], rows, prefix, query=True, gain=1 / 16)
            context, centered, denominators = _program(
                attention, (q, k, v), (SCORE_TOWERS, SCORE_TOWERS, VALUE_TOWERS), CONTEXT_TOWERS,
                rows=rows, prefix=prefix, **replay_state,
            )
            lower, upper = MEAN_CENTERED_SCORE_RANGE
            scaled_centered = tuple(16 * x for x in centered)
            if not lower <= scaled_centered[0] <= scaled_centered[1] <= upper:
                return dict(report, status="centered-range-refusal", phase=ordinal, head=head,
                            scaled_centered=scaled_centered), ()
            if context is None:
                return dict(report, status="denominator-unresolved", phase=ordinal, head=head,
                            denominator_bounds=denominators), ()
            if context_cuts is not None:
                # The O projection only consumes part of this tile. The full
                # Q21 ciphertext includes other token diagonals and padding.
                context_cuts.append((rows, prefix, head, _semantic_cut_cap(context, "context")))
            checks.append({"centered_scores": scaled_centered, "denominators": denominators})
            weights = _dense_weights(output[head], np.arange(WIDTH), FEATURES, FEATURES, WIDTH)
            projected = _dot(*(v.reshape(-1, STRIDE)[:FEATURES, :rows].T for v in context),
                             weights, np.zeros(WIDTH))
            totals = _plus(totals, projected)
        skip = np.frombuffer(residual, dtype="<f8")
        if fourfold:
            skip = (_q54_fourfold(skip, 1 / 16, "skip") if generated_limits
                    else _q54_exact_ldexp(skip, 2, "skip"))
        box = _plus(tuple(_pack(v) for v in totals), _point(skip))
        if fourfold:
            box = tuple(_q54_exact_ldexp(value, -2, "Q20") for value in box)
        deficits.extend(_row_deficits(box, ideal[ordinal], prefix, rows))
        residual_boxes.append((ideal[ordinal], box))
        quotes[ordinal]["rms_coordinate"] = rms_coordinate
        quotes[ordinal]["heads"] = checks
    status = "deterministic-slack" if all(row["remaining_slack"] > 0 for row in deficits) else "deficit-unresolved"
    if any(Fraction(row["l2_lower"]) >= UPSTREAM_L2 for row in deficits):
        status = "deterministic-deficit"
    return dict(report, status=status, rows=deficits), tuple(residual_boxes)


def _generated_q54_fourfold_clear(staged, binding, candidate, fixture, *, early_value=False,
                                 delayed_value=False, ideal=None, check_work=None):
    _require_generated_payload(fixture, _CLIENT_PIN, "client fixture")
    if candidate.wire.startswith((_RESCALED_RMS_CLEAR, _RESCALED_RMS_DESCRIPTOR_CLEAR)):
        raise ValueError("Q54 RMS rescale is not part of the pinned provider/client fixture")
    return _fourfold_clear(staged, binding, candidate, early_value=early_value, delayed_value=delayed_value,
                           ideal=ideal, check_work=check_work)[2]


def _fourfold_clear(staged, binding, candidate, *, early_value=False, delayed_value=False,
                     generated_limits=True, ideal=None, check_work=None, context_cuts=None, descriptor_k4=False):
    cut_options = {} if context_cuts is None else {"context_cuts": context_cuts}
    if descriptor_k4:
        cut_options["descriptor_k4"] = True
    replay, boxes = _replay_candidate(staged, binding, candidate.wire, candidate, fourfold=True,
                                      early_value=early_value, delayed_value=delayed_value,
                                      generated_limits=generated_limits, ideal=ideal, check_work=check_work,
                                      **cut_options)
    if generated_limits:
        rescaled = candidate.wire.startswith(_RESCALED_RMS_CLEAR)
        expected = _RESCALED_RMS_CLEAR_PLAN if rescaled else _CLEAR_PLAN
        if replay["sha256"] != expected or replay["status"] != "deterministic-slack":
            raise ValueError("generated Q54 fourfold residual enclosure differs")
        if (delayed_value or rescaled) and tuple(row["position"] for row in replay["rows"]) != POSITIONS:
            raise ValueError("generated Q54 delayed value row coverage differs")
        residuals = _residual_midpoints(tuple(box for _, box in boxes))
    else:
        if replay["status"] != "deterministic-slack":
            # The delayed arm runs only after ordinary replay established slack.
            if delayed_value:
                raise ValueError("Q54 delayed value replay status differs")
            raise ValueError(f"Q54 trained clear replay: {replay['status']}")
        if (tuple(row["position"] for row in replay["rows"]) != POSITIONS
                or not all(Fraction(row["l2_upper"]) < UPSTREAM_L2 for row in replay["rows"])):
            raise ValueError("Q54 trained clear residual does not meet the strict six-row L2 bound")
        residuals = []
        for _, (lower, upper) in boxes:
            midpoint = lower / 2 + upper / 2
            if np.any((midpoint < lower) | (midpoint > upper)):
                raise ValueError("Q54 trained clear residual midpoint outside replay enclosure")
            residuals.append(midpoint)
    if check_work is not None:
        check_work()
    terminals = _q54_fourfold_terminals(candidate.tail_plan, residuals, generated_limits=generated_limits,
                                       check_work=None if generated_limits else check_work)
    return replay, boxes, terminals


def _check_q54_clear_terminals(original, rewritten, label):
    for (_, rows), before, after in zip(MIXED_PHASES, original, rewritten, strict=True):
        if (not np.array_equal(before.view(np.uint64), after.view(np.uint64))
                or np.any(after.reshape(2, tail_control.WIDTH, tail_control.STRIDE)[..., rows:])):
            raise ValueError(f"generated Q54 {label} changed clear terminals or padding")


def _generated_q54_early_value_clear(staged, binding, candidate, fixture):
    original = _generated_q54_fourfold_clear(staged, binding, candidate, fixture)
    rewritten = _generated_q54_fourfold_clear(staged, binding, candidate, fixture, early_value=True)
    _check_q54_clear_terminals(original, rewritten, "early value")
    return rewritten


def _generated_q54_delayed_value_clear(staged, binding, skip, fixture, *, selector, route):
    """CPU-only contract: no wire selector, native admission or role dispatch."""
    if selector != "delayed-product-rescale" or route is not TailProfile.CONTINUATION_PRE64:
        raise ValueError("generated Q54 delayed value selector or route differs")
    candidate = _checked_generated_candidate(staged, binding, skip)
    _split_generated_candidate(candidate)
    delayed = _checked_delayed_value_terminals(staged, binding, candidate, fixture)
    return delayed, tuple(phase["delayed_value_logical_attention"] for phase in candidate.quotes)


def _checked_delayed_value_terminals(staged, binding, candidate, fixture, *, ideal=None, check_work=None):
    _check_generated_clear_wire(candidate.wire, rms_rescale=1)
    _require_generated_payload(fixture, _CLIENT_PIN, "client fixture")
    return _compare_delayed_value_clear(staged, binding, candidate, ideal=ideal, check_work=check_work)[1]


def _bind_refined_semantic_wire(staged, binding, candidate, check_work, *, manifest=_REFINED_RMS_CLEAR):
    """Bind the replay inputs and every serialized component without copying the wire."""
    if type(candidate.wire) is not bytes or candidate.tail_plan is None:
        raise ValueError("invalid combined Q54 semantic wire")
    wire = memoryview(candidate.wire)
    cursor = 0

    def consume(part):
        nonlocal cursor
        if type(part) is not bytes or wire[cursor:cursor + len(part)] != part:
            raise ValueError("combined Q54 semantic wire parts differ")
        cursor += len(part)

    consume(manifest + pack("<4H", Q, P, SCALE_BITS, 0) + bytes.fromhex(binding.sha256))
    embeddings = staged[0]  # The caller owns the descriptor snapshot used to create the candidate.
    if not np.array_equal(candidate.embeddings, embeddings):
        raise ValueError("combined Q54 semantic embeddings differ")
    for ordinal, ((rows, prefix), (source, norm, table, attention, skip)) in enumerate(
        zip(TWO_DECODE_SHAPES, candidate.phases, strict=True)
    ):
        if check_work is not None:
            check_work()
        active = embeddings[prefix - rows:prefix]
        expected_skip = _pack(active[:, :WIDTH]).astype("<f8", copy=False).tobytes()
        if not np.array_equal(source, pack_rows(active)) or skip != expected_skip:
            raise ValueError("combined Q54 semantic source or skip differs")
        for part in (_phase_metadata(ordinal, rows, prefix), norm, table, attention, skip):
            consume(part)
    consume(candidate.output)
    for rms, _ in candidate.tail_plan.rms:
        consume(rms)
    consume(candidate.tail_plan.suffix)
    if cursor != len(wire):
        raise ValueError("combined Q54 semantic wire extent differs")


def _check_semantic_box(box, label, *, rows=None):
    lo, hi = box
    if (any(value.shape != (SLOTS,) or not np.isfinite(value).all() for value in box)
            or np.any(lo > hi)):
        raise ValueError(f"invalid Q54 {label} semantic box")
    if rows is not None and any(np.any(value.reshape(WIDTH, STRIDE)[:, rows:]) for value in box):
        raise ValueError(f"nonzero Q54 {label} semantic padding")


def _semantic_cut_cap(box, label, *, rows=None):
    _check_semantic_box(box, label, rows=rows)
    lo, hi = _extent(box)
    return max(-lo, hi)


def _semantic_tail_program(records, source, rows, *, affine_index=None):
    values = [source]
    for index, record in enumerate(records):
        op, left, rhs = unpack_from("<HHH", record)
        result = _interval_step(values, op, left, rhs, record)
        _check_semantic_box(result, "tail operation")
        if index == affine_index:
            _check_semantic_box(result, "post-attention RMS coordinate", rows=rows)
            lo, hi = _extent(result)
            if op != 6 or not -1 <= lo <= hi <= 1:
                raise ValueError("Q54 post-attention RMS coordinate outside fixed domain")
        values.append(result)
    return values[-1]


def _check_refined_semantic_cuts(candidate, context_cuts, delayed_boxes, *, check_work=None):
    """Screen the local semantic envelope; neither chain ideals nor certify encrypted slots."""
    from examples.benchmarks.openfhe_q54_coefficient_bounds import _check_delayed_fourfold_coefficients

    expected = tuple((rows, prefix, head) for rows, prefix in TWO_DECODE_SHAPES for head in range(2))
    if tuple(cut[:3] for cut in context_cuts) != expected:
        raise ValueError("combined Q54 semantic context cut order or coverage differs")
    plan = candidate.tail_plan
    silu, offset = _records(plan.suffix, 0, SILU_RECORDS)
    tables = np.frombuffer(plan.suffix, dtype="<f8", offset=offset).reshape(3, WIDTH, WIDTH)
    gate, up, _ = tables  # Down is already folded; the checker consumes the original suffix.
    tiles = gate, _q54_exact_ldexp(up, 2, "up")
    dense = SimpleNamespace(
        encoder=SimpleNamespace(slot_count=lambda: SLOTS),
        rotate=_roll_box,
        multiply_plain=lambda box, coefficients: _times(box, _point(np.asarray(coefficients))),
        add=_plus,
    )
    # The pre64 shift follows the affine multiply; the ×4 program
    # removes the first two doublings and retains the affine coefficients.
    affine = tail_packed.AFFINE_RECORD + tail_packed._gain_steps(REDUCTION_GAIN) - 2
    normalized_caps, gated_caps = [], []
    for (rows, prefix), (phase, box), (wire, _) in zip(TWO_DECODE_SHAPES, delayed_boxes, plan.rms, strict=True):
        if check_work is not None:
            check_work()
        if (phase.rows, phase.prefix) != (rows, prefix):
            raise ValueError("combined Q54 semantic residual cut order differs")
        _check_semantic_box(box, "residual", rows=rows)
        carried = tuple(_q54_exact_ldexp(endpoint, 2, "Q20 residual") for endpoint in box)
        rms, end = _records(wire, 0, CONTINUATION_RMS_RECORDS)
        if end != len(wire):
            raise ValueError("combined Q54 semantic RMS extent differs")
        normalized = _semantic_tail_program(_q54_fourfold_rms(rms), carried, rows, affine_index=affine)
        normalized_caps.append(_semantic_cut_cap(normalized, "normalized", rows=rows))
        gate_box, up_box = _dense_tiles(dense, normalized, tiles, rows, STRIDE, tail_packed.BABIES)
        if _semantic_cut_cap(gate_box, "gate", rows=rows) > 1:
            raise ValueError("Q54 gate outside the fixed SiLU interval")
        _check_semantic_box(up_box, "up", rows=rows)
        activated = _semantic_tail_program(silu, gate_box, rows)
        gated_caps.append(_semantic_cut_cap(_times(activated, up_box), "gated", rows=rows))

    _check_delayed_fourfold_coefficients(
        candidate.output, tuple(phase[-1] for phase in candidate.phases), plan.suffix,
        context_caps=tuple((a[-1], b[-1]) for a, b in zip(context_cuts[::2], context_cuts[1::2], strict=True)),
        normalized_caps=tuple(normalized_caps), gated_caps=tuple(gated_caps), check_work=check_work,
    )


def _compare_delayed_value_clear(staged, binding, candidate, *, generated_limits=True, ideal=None, check_work=None,
                                 descriptor_k4=False):
    combined_k1 = not generated_limits and candidate.wire.startswith(_REFINED_RMS_CLEAR)
    if combined_k1:
        _bind_refined_semantic_wire(staged, binding, candidate, check_work)
    options = dict(generated_limits=generated_limits, ideal=ideal, check_work=check_work)
    if descriptor_k4:
        options["descriptor_k4"] = True
    ordinary, ordinary_boxes, ordinary_terminals = _fourfold_clear(staged, binding, candidate, **options)
    if check_work is not None:
        check_work()
    checks = [(phase["rms_coordinate"], phase["heads"]) for phase in ordinary["phases"]]
    context_cuts = []
    combined = combined_k1 or descriptor_k4
    delayed_options = dict(options, context_cuts=context_cuts) if combined else options
    delayed, delayed_boxes, delayed_terminals = _fourfold_clear(staged, binding, candidate, delayed_value=True,
                                                                **delayed_options)
    if check_work is not None:
        check_work()
    if (ordinary["scaled_energy"] != delayed["scaled_energy"]
            or checks != [(phase["rms_coordinate"], phase["heads"]) for phase in delayed["phases"]]):
        raise ValueError("generated Q54 delayed value interval checks differ")
    for (_, before), (_, after) in zip(ordinary_boxes, delayed_boxes, strict=True):
        if not all(np.array_equal(a.view(np.uint64), b.view(np.uint64)) for a, b in zip(before, after, strict=True)):
            raise ValueError("Q54 delayed value changed semantic residual boxes")
    _check_q54_clear_terminals(ordinary_terminals, delayed_terminals, "delayed value")
    if combined:
        _check_refined_semantic_cuts(candidate, context_cuts, delayed_boxes, check_work=check_work)
    return delayed, delayed_terminals


def _q54_ciphertext_frame_bytes(towers):
    # Canonical scale word and two uint64 coefficient arrays for ring N.
    return 8 + (16 * 131_072) * towers


def _tail_ownership_model(tail_plan, upstream_phases):
    # These are static ciphertext inventories, excluding allocator, key and
    # CKKS scratch. No ciphertext spool or native ownership is exercised.
    kv_towers = SCORE_TOWERS + VALUE_TOWERS
    prior_reply_towers = tail_control.RMS_TOWERS + tail_control.TERMINAL_TOWERS

    silu_end = _records(tail_plan.suffix, 0, SILU_RECORDS)[1]
    silu_wire = tail_plan.suffix[:silu_end]
    silu = _packed_admission(
        silu_wire, "Q54 tail SiLU", (9,), 4, operation_cap=_RMS_OPERATIONS,
        tower_cap=tail_control.LIVE_CAP, retained_values=2,
    )
    if silu["operations"] != SILU_RECORDS or silu["live_towers"] != 57:
        raise ValueError("Q54 continuation SiLU schedule drift")
    _coefficient_limit(np.frombuffer(tail_plan.suffix, dtype="<f8", offset=silu_end), 2, "Q54 tail dense")
    phases = []
    for ordinal, ((encoded, _), upstream_phase) in enumerate(zip(tail_plan.rms, upstream_phases, strict=True)):
        rms = _packed_admission(
            encoded, "Q54 tail RMS", (RESIDUAL_TOWERS,), tail_control.RMS_TOWERS,
            operation_cap=_RMS_OPERATIONS, tower_cap=tail_control.LIVE_CAP, retained_values=1,
        )
        if rms["operations"] != CONTINUATION_RMS_RECORDS or rms["live_towers"] != 193:
            raise ValueError("Q54 continuation tail schedule drift")
        with_residual = rms["live_towers"] + RESIDUAL_TOWERS
        kv_at_tail = kv_towers if ordinal + 1 < len(upstream_phases) else 0
        phases.append({
            "prefix": upstream_phase["prefix"],
            "rms_sole_owner": rms,
            "rms_retained_residual": {
                "live_towers": with_residual, "live_tower_cap": tail_control.LIVE_CAP, "status": "tower-limit-refusal",
            },
            "rms_with_unspooled_prior_reply_towers": rms["live_towers"] + ordinal * prior_reply_towers,
            "rms_with_resident_kv_towers": rms["live_towers"] + kv_at_tail,
            "input_rms_with_resident_prior_kv_towers": (
                upstream_phase["input_norm"]["live_towers"] + (kv_towers if ordinal else 0)
            ),
            "kv_restore_before_append_towers": kv_towers if ordinal else 0,
            "kv_spool_after_attention_towers": kv_at_tail,
        })
    return {
        "status": "conditional packed-plan fit only; evaluator isolation unqualified",
        "residual_spool": {
            "owner": "evaluator-local", "towers": RESIDUAL_TOWERS,
            "frame_bytes": _q54_ciphertext_frame_bytes(RESIDUAL_TOWERS),
            "write": "before sole-owner tail RMS", "reload": "same ciphertext, only at terminal skip",
        },
        "kv_spool": {
            "owner": "evaluator-local", "tower_pair": [SCORE_TOWERS, VALUE_TOWERS],
            "pair_frame_bytes": _q54_ciphertext_frame_bytes(SCORE_TOWERS) + _q54_ciphertext_frame_bytes(VALUE_TOWERS),
            "write": "after attention at prefixes 4 and 5",
            "reload": "after next input RMS, before append; retire after final attention",
        },
        "required_isolation": (
            "exact one-use residual and KV reloads; retire or spool prior reply pairs; "
            "qualify attention co-owners, key schedule and scratch/RSS separately"
        ),
        "required_spool_binding": (
            "evaluator-held digest of exact ciphertext, bound to epoch, phase, basis, role and prefix; "
            "ordered one-use reload, abort and retire on mismatch, truncation or replay"
        ),
        "silu": silu,
        "silu_with_rms_and_up_towers": silu["live_towers"] + tail_control.RMS_TOWERS + 9,
        # During the up projection the gate is already Q9. The input and
        # seven baby rotations remain Q10, as do the old sum, current term,
        # and new sum before ModReduce. The term's encoded plaintext is
        # separately priced as one polynomial in the sealed quote.
        "dense_stage_towers": (8 + 3) * tail_control.RMS_TOWERS + (tail_control.RMS_TOWERS - 1),
        "skip_stage_towers": tail_control.RMS_TOWERS + 2 * RESIDUAL_TOWERS + 3 * tail_control.TERMINAL_TOWERS,
        "phases": phases,
    }


def _composed_clear(staged, binding, skip, serialized, *, tail_profile=None):
    candidate = _candidate(staged, binding, skip, tail_profile=tail_profile)
    tail_plan = candidate.tail_plan
    upstream, boxes = _replay_candidate(staged, binding, serialized, candidate)
    report = {"operand_sha256": binding.sha256, "upstream": upstream,
              "scope": "generated CPU replay only; no native, trained or protected-execution qualification"}
    if upstream["status"] != "deterministic-slack":
        return dict(report, status=upstream["status"])
    # Use the packed replay interval midpoint, which inherits its proved L2
    # bound. Keep the independent dense ideal boxes and centre for comparison.
    phases, intervals = zip(*boxes, strict=True)
    residuals = _residual_midpoints(intervals)
    tail = _fixed_tail_clear(
        binding.tokens, phases, staged[4], staged[5], replay_residuals=residuals, continuation_plan=tail_plan,
    )
    if tail_plan is not None:
        tail["profile"] = dict(tail["profile"], wire_profile=tail_profile.name)
        tail["sha256"] = sha256(tail_plan.wire()).hexdigest()
        tail["ownership_model"] = candidate.tail_ownership
    return dict(report, status=tail["status"], tail=tail)


def _residual_midpoints(intervals):
    return tuple(np.clip(lower / 2 + upper / 2, lower, upper) for lower, upper in intervals)


def _generated_composition_operands():
    staged, binding, _ = generated_control()
    bits = np.random.default_rng(643).integers(0, 2, (len(POSITIONS), HIDDEN))
    embeddings = np.copysign((15 + bits) / 1024, staged[0]).astype(np.float32)
    staged = (embeddings, *staged[1:3], staged[3] / 32, *staged[4:])
    binding = replace(binding, sha256=descriptor_operand_digest(staged))
    return staged, binding, embeddings[:, :WIDTH].copy()


def _check_generated_clear_wire(wire, rms_rescale):
    if rms_rescale == 4:
        manifest, length, digest = _RESCALED_RMS_CLEAR, _RESCALED_RMS_CLEAR_BYTES, _RESCALED_RMS_CLEAR_PLAN
    else:
        manifest, length, digest = TailProfile.CONTINUATION_PRE64.value, _CLEAR_BYTES, _CLEAR_PLAN
    if (type(wire) is not bytes or not wire.startswith(manifest)
            or len(wire) != length or sha256(wire).hexdigest() != digest):
        raise ValueError("generated Q54 clear plan pin differs")
    return manifest


def _checked_generated_candidate(staged, binding, skip, *, check_work=None, rms_rescale=1):
    _validate_rms_rescale(rms_rescale)
    if binding.sha256 != _GENERATED_OPERAND or descriptor_operand_digest(staged) != _GENERATED_OPERAND:
        raise ValueError("generated Q54 operand digest differs")
    if check_work is not None:
        check_work()
    refined = rms_rescale == 4
    candidate = _candidate(staged, binding, skip, tail_profile=TailProfile.CONTINUATION_PRE64, check_work=check_work,
                           refined=refined, refined_rms=refined, rms_rescale=rms_rescale)
    if check_work is not None:
        check_work()
    _check_generated_clear_wire(candidate.wire, rms_rescale)
    return candidate


def _fresh_tail_material(staged, binding, candidate, *, balanced_mlp=False):
    """Derive generated-only Q20 ingress from the pinned clear replay."""
    tail = candidate.tail_plan.wire()
    if sha256(tail).hexdigest() != _CONTINUATION_TAIL or not candidate.wire.endswith(tail):
        raise ValueError("generated Q54 continuation tail pin differs")
    plan = _require_generated_payload(
        _FRESH_TAIL_MANIFEST + bytes.fromhex(_CLEAR_PLAN) + bytes.fromhex(_CONTINUATION_TAIL) + tail,
        _FRESH_TAIL_PLAN_PIN, "fresh-tail provider plan",
    )
    # The pinned frame owns the wire now. Release its temporary 3.64 MB
    # tail copy before the balanced replay allocates two 128 KiB tables.
    del tail
    replay, boxes = _replay_candidate(staged, binding, candidate.wire, candidate)
    if replay["sha256"] != _CLEAR_PLAN or replay["status"] != "deterministic-slack":
        raise ValueError("generated Q54 fresh-tail requires the pinned clear residual enclosure")
    phases, intervals = zip(*boxes, strict=True)
    residuals = _residual_midpoints(intervals)
    for phase, residual in zip(phases, residuals, strict=True):
        if (residual.shape != (SLOTS,) or not np.isfinite(residual).all()
                or np.any(residual.reshape(WIDTH, STRIDE)[:, phase.rows:])):
            raise ValueError("invalid generated Q54 fresh residual")
    terminals = []
    clear = _fixed_tail_clear(
        binding.tokens, phases, staged[4], staged[5], replay_residuals=residuals,
        continuation_plan=candidate.tail_plan, collect_terminal=terminals.append, balanced_mlp=balanced_mlp,
    )
    if clear["status"] != "fixed-token-pass" or clear["checked_terminal_slots"] != 24_576:
        raise ValueError("generated Q54 fresh-tail clear qualification differs")
    fixture = b"".join(residual.astype("<f8", copy=False).tobytes() for residual in residuals)
    return (
        plan,
        _require_generated_payload(fixture, _FRESH_TAIL_FIXTURE_PIN, "fresh-tail client fixture"),
        tuple(terminals),
    )


def generated_fresh_tail():
    """Return separately pinned provider and client artifacts for the matched Q54 control."""
    staged, binding, skip = _generated_composition_operands()
    plan, fixture, _ = _fresh_tail_material(staged, binding, _checked_generated_candidate(staged, binding, skip))
    return plan, fixture


def _split_generated_candidate(candidate, *, rms_rescale=1, compact48=False):
    _validate_rms_rescale(rms_rescale)
    if type(compact48) is not bool or (compact48 and rms_rescale != 4):
        raise ValueError("compact48 requires generated K4")
    if isinstance(candidate.wire, bytes) and candidate.wire.startswith(_RESCALED_RMS_DESCRIPTOR_CLEAR):
        raise ValueError("Q54 descriptor K4 is not part of the pinned provider/client fixture")
    clear_manifest = _check_generated_clear_wire(candidate.wire, rms_rescale)
    if rms_rescale == 4:
        sealed_manifest = _RESCALED_RMS_SEALED
        provider_pin = _COMPACT48_PROVIDER_PIN if compact48 else _RESCALED_RMS_PROVIDER_PIN
    else:
        sealed_manifest, provider_pin = _SEALED_MANIFEST, _PROVIDER_PIN
    if candidate.tail_plan is None:
        raise ValueError("generated Q54 split requires the PRE64 tail")
    provider, fixture = _split_q54_candidate(candidate, clear_manifest, sealed_manifest, _GENERATED_OPERAND,
                                              compact48=compact48)
    return (_require_generated_payload(provider, provider_pin, "provider plan"),
            _require_generated_payload(fixture, _CLIENT_PIN, "client fixture"))


def _split_descriptor_k4_candidate(candidate, staged, binding, skip, *, checked_clear_sha256):
    """Split an already checked descriptor K4 candidate for private offline use.

    Caller supplies the digest from its completed clear checks on the same
    owned snapshot. This checks correspondence to that snapshot and digest;
    it does not qualify the plan or authenticate checkpoint provenance.
    """
    wire = candidate.wire
    if (type(wire) is not bytes or not wire.startswith(_RESCALED_RMS_DESCRIPTOR_CLEAR)
            or len(wire) != _DESCRIPTOR_K4_CLEAR_BYTES or candidate.tail_plan is None):
        raise ValueError("Q54 descriptor K4 clear manifest, extent or tail differs")
    if type(checked_clear_sha256) is not str or sha256(wire).hexdigest() != checked_clear_sha256:
        raise ValueError("Q54 descriptor K4 checked clear plan digest differs")
    embeddings = _bind(staged, binding)[0]
    if binding.sha256 == _GENERATED_OPERAND:
        raise ValueError("Q54 descriptor K4 split cannot substitute the pinned generated operand")
    if (type(skip) is not np.ndarray or skip.dtype != np.float32 or skip.shape != (len(POSITIONS), WIDTH)
            or not np.array_equal(skip.astype("<f4", copy=False).view("<u4"), embeddings[:, :WIDTH].view("<u4"))):
        raise ValueError("Q54 descriptor K4 independent skip differs from the bound operand")
    if (type(candidate.embeddings) is not np.ndarray or candidate.embeddings.dtype != np.dtype("<f4")
            or not np.array_equal(candidate.embeddings.view("<u4"), embeddings.view("<u4"))
            or len(candidate.output) != 2 * FEATURES * WIDTH * 8
            or tuple(len(rms) for rms, _ in candidate.tail_plan.rms) != (_K4_TAIL_RMS_BYTES,) * len(MIXED_PHASES)
            or len(candidate.tail_plan.suffix) != _K4_TAIL_SUFFIX_BYTES):
        raise ValueError("Q54 descriptor K4 embeddings, output or tail geometry differs")
    (rms_ops, rms_bytes, _), (attention_ops, attention_bytes, _) = _K4_PACKED_GEOMETRY
    for (rows, _), (_, rms, qkv, attention, phase_skip) in zip(TWO_DECODE_SHAPES, candidate.phases, strict=True):
        if (any(type(part) is not bytes for part in (rms, qkv, attention, phase_skip))
                or len(rms) != rms_bytes or unpack_from("<H", rms)[0] != rms_ops
                or len(qkv) != (2 * TILE_WIDTH**2 * rows + 2 * SLOTS) * 8
                or len(attention) != attention_bytes or unpack_from("<H", attention)[0] != attention_ops
                or len(phase_skip) != _SLOT_BYTES):
            raise ValueError("Q54 descriptor K4 packed phase geometry differs")
    provider, fixture = _split_q54_candidate(
        candidate, _RESCALED_RMS_DESCRIPTOR_CLEAR, _RESCALED_RMS_DESCRIPTOR_SEALED, binding.sha256,
        expected_embeddings=embeddings,
    )
    if len(provider) != _DESCRIPTOR_K4_PROVIDER_BYTES or len(fixture) != _DESCRIPTOR_K4_FIXTURE_BYTES:
        raise ValueError("Q54 descriptor K4 split extent differs")
    return provider, fixture


def _split_q54_candidate(candidate, clear_manifest, sealed_manifest, operand_sha256, *, expected_embeddings=None,
                         compact48=False):
    """Walk checked clear boundaries; borrow provider slices until the final join."""

    wire = memoryview(candidate.wire)
    start = cursor = len(clear_manifest)
    parts, fixture = [sealed_manifest], []

    def consume(part):
        nonlocal cursor
        if type(part) is not bytes or wire[cursor:cursor + len(part)] != part:
            raise ValueError("Q54 split wire parts differ")
        cursor += len(part)

    consume(pack("<4H", Q, P, SCALE_BITS, 0) + bytes.fromhex(operand_sha256))
    if compact48:
        # The checked clear reference is shared. Replace only the sealed scale
        # word before the join, without allocating another full provider plan.
        parts.append(pack("<4H", Q, P, 48, 0) + bytes.fromhex(operand_sha256))
        start = cursor
    for ordinal, ((rows, prefix), (source, rms, qkv, attention, skip)) in enumerate(
        zip(TWO_DECODE_SHAPES, candidate.phases, strict=True)
    ):
        for part in (_phase_metadata(ordinal, rows, prefix), rms, qkv, attention):
            consume(part)
        if len(skip) != _SLOT_BYTES:
            raise ValueError("Q54 skip boundary differs")
        parts.append(wire[start:cursor])
        consume(skip)
        start = cursor
        if expected_embeddings is None:
            source_payload = np.asarray(source, dtype="<f8").tobytes()
        else:
            active = expected_embeddings[prefix - rows:prefix]
            if (type(source) is not np.ndarray or source.dtype != np.dtype("<f8")
                    or source.shape != (SLOTS,) or not source.flags.c_contiguous):
                raise ValueError("Q54 descriptor K4 packed source geometry differs")
            source_payload = memoryview(pack_rows(active)).cast("B")
            if (memoryview(source).cast("B") != source_payload
                    or skip != memoryview(_pack(active[:, :WIDTH]).astype("<f8", copy=False)).cast("B")):
                raise ValueError("Q54 descriptor K4 packed source or skip differs")
        fixture.extend((source_payload, skip))
    consume(candidate.output)
    for rms, _ in candidate.tail_plan.rms:
        consume(rms)
    consume(candidate.tail_plan.suffix)
    if cursor != len(wire):
        raise ValueError("Q54 split wire extent differs")
    parts.append(wire[start:cursor])
    return b"".join(parts), b"".join(fixture)


def generated_k4_sealed_continuation(*, compact48=False):
    """Build the pinned K4 provider plan and client fixture for offline comparison."""
    candidate = _checked_generated_candidate(*_generated_composition_operands(), rms_rescale=4)
    return _split_generated_candidate(candidate, rms_rescale=4, compact48=compact48)


def _require_generated_payload(data, pin, label):
    length, sha, native_digest = pin
    if (len(data) != length or sha256(data).hexdigest() != sha
            or blake2b(data, digest_size=32).hexdigest() != native_digest):
        raise ValueError(f"generated Q54 {label} pin differs")
    return data


def _sealed_continuation_quote(candidate):
    return _sealed_owner_quote(candidate, rms_rescale=1)


def _sealed_owner_quote(candidate, *, rms_rescale, compact48=False):
    """Price the required owner cadence; this is not a measured native fit."""
    mib = 1 << 20
    tail = candidate.tail_ownership
    phases = [dict(phase, post_attention_norm=row["rms_sole_owner"], silu=tail["silu"])
              for phase, row in zip(candidate.quotes, tail["phases"], strict=True)]
    norm, attention, tail_rms = ("input_norm", "attention", "post_attention_norm")
    k4 = rms_rescale == 4
    expected = ((102, 505), (143, 226), (123, 193), (26, 57)) if k4 else (
        (72, 634), (136, 402), (123, 193), (26, 57),
    )
    for phase in phases:
        if tuple((phase[arm]["operations"], phase[arm]["live_towers"])
                 for arm in (norm, attention, tail_rms, "silu")) != expected:
            raise ValueError("generated Q54 packed schedule drift")
    # Two polynomials per HYBRID digit; one Q or P limb is 1 MiB.
    if compact48:
        if not k4:
            raise ValueError("compact48 requires the K4 schedule")
        key = 2 * 3 * (Q + 15) * mib
        counts, records, imports = [4, 2, 4, 4, 3], 6, 21
    else:
        key = 2 * 2 * (Q + P) * mib
        counts, records, imports = [7, 2, 4, 6, 6], 9, 36
    keys = key_spool_quote(key, phases, compact=compact48)
    if (keys["stage_key_counts"] != [counts] * len(TWO_DECODE_SHAPES)
            or keys["coefficient_bytes_on_disk"] != records * key or keys["read_bytes"] != imports * key):
        raise ValueError("generated Q54 key cadence has unpriced overlap")
    # Retain the existing K/V owners through both heads without cloning their
    # coefficients. Add the other Q or prior O, whichever is larger.
    shared_attention = max(
        _packed_admission(
            phase[3], "Q54 attention with held K/V", (SCORE_TOWERS, SCORE_TOWERS, VALUE_TOWERS), CONTEXT_TOWERS,
            operation_cap=_ATTENTION_OPERATIONS, tower_cap=_ATTENTION_LIVE_TOWERS + SCORE_TOWERS + VALUE_TOWERS,
            retained_values=2, retained_inputs=(1, 2),
        )["live_towers"]
        for phase in candidate.phases
    )
    # RMS takes the original without copying it; the sealed slot owns no
    # coefficient arrays. Both previous reply owners must expire before Norm.
    tail_towers = {
        "dense": tail["dense_stage_towers"],
        "silu": tail["silu_with_rms_and_up_towers"],
        "skip_add": tail["skip_stage_towers"],
        "internal_pair": tail_control.RMS_TOWERS + tail_control.TERMINAL_TOWERS,
    }
    logical_stage_towers = {
        "input_rms": max(phase[norm]["live_towers"] for phase in phases),
        # Eight Q45 source/baby owners, sum/term/result, and the completed Q44 tile.
        "qkv_dense": 11 * RMS_TOWERS + QKV_TOWERS,
        # Old and new K/V, both add operands may be cloned, and the Q tile.
        "kv_restore_append": 2 * (SCORE_TOWERS + VALUE_TOWERS) + 2 * SCORE_TOWERS + QKV_TOWERS,
        # During query repack: Q tile, previous query, resident K/V, four
        # babies and at most three Q44 arithmetic temporaries.
        "repack": 8 * QKV_TOWERS + 2 * SCORE_TOWERS + VALUE_TOWERS,
        "attention_with_coowners": shared_attention + max(SCORE_TOWERS, RESIDUAL_TOWERS),
        "output_dense": 11 * CONTEXT_TOWERS + SCORE_TOWERS + VALUE_TOWERS
        + max(SCORE_TOWERS, RESIDUAL_TOWERS),
        # Output tile, encrypted skip and computed result; no resident KV.
        "residual_add_seal": 3 * RESIDUAL_TOWERS,
        "tail_rms": max(phase[tail_rms]["live_towers"] for phase in phases),
        "tail_mlp": max(tail_towers.values()),
    }
    baseline_towers = {
        "input_rms": 634, "qkv_dense": 539, "kv_restore_append": 264, "repack": 462,
        "attention_with_coowners": 488, "output_dense": 341, "residual_add_seal": 60,
        "tail_rms": 193, "tail_mlp": 119,
    }
    expected_towers = dict(baseline_towers, input_rms=505, attention_with_coowners=312) if k4 else baseline_towers
    if logical_stage_towers != expected_towers or tail_towers != {
        "dense": 119, "silu": 76, "skip_add": 56, "internal_pair": 12,
    }:
        raise ValueError("generated Q54 ciphertext cadence has unpriced overlap")
    stage_towers = baseline_towers
    qkv_input_towers = RMS_TOWERS
    if k4:
        # Eager last-use counts are parser results, not refined evaluator
        # peaks. Keep the previous owner reservation and check that it covers
        # one extra limb per live SSA, one RMS alignment clone, and attention's
        # alignment clone, score carry and separate weight-fork owner.
        rms_bound = logical_stage_towers["input_rms"] + max(phase[norm]["live_values"] for phase in phases) + Q
        attention_bound = logical_stage_towers["attention_with_coowners"] + _LIVE_VALUES + 2 * SCORE_TOWERS + 28
        if rms_bound > stage_towers["input_rms"] or attention_bound > stage_towers["attention_with_coowners"]:
            raise ValueError("generated Q54 K4 delayed owners exceed the coefficient reservation")
        # K4 hands Q46/degree-2 gamma to dense projection before its drop.
        # Charge all Q45 owners and the encoded plaintext at Q46.
        qkv_input_towers += 1
        stage_towers = dict(stage_towers, qkv_dense=11 * qkv_input_towers + QKV_TOWERS)
    reply_pair_bytes = _q54_ciphertext_frame_bytes(tail_control.RMS_TOWERS) + _q54_ciphertext_frame_bytes(
        tail_control.TERMINAL_TOWERS,
    )
    ciphertext_spools = {
        "kv": tail["kv_spool"]["pair_frame_bytes"],
        "residual": tail["residual_spool"]["frame_bytes"],
        "replies": len(phases) * reply_pair_bytes,
    }
    # Phase 1 tail: next KV pair and residual are sealed, one prior reply
    # remains on disk. Residual closes before appending; phase 2 discards KV.
    ciphertext_spool_live_peak = ciphertext_spools["kv"] + ciphertext_spools["residual"] + reply_pair_bytes
    spool_bytes = sum(ciphertext_spools.values())
    provider_bytes = (_RESCALED_RMS_PROVIDER_PIN if k4 else _PROVIDER_PIN)[0]
    clear_bytes = _RESCALED_RMS_CLEAR_BYTES if k4 else _CLEAR_BYTES
    disk = keys["coefficient_bytes_on_disk"] + provider_bytes + spool_bytes
    conservative_disk = keys["coefficient_bytes_on_disk"] + clear_bytes + spool_bytes
    if conservative_disk > TRAINED_LIVE_SCRATCH_FLOOR:
        raise ValueError("generated Q54 scratch estimate exceeds the 3 GiB floor")
    common = {"contexts_and_driver": 768 * mib, "pipe_buffers": 3 * mib,
              "client_slot_workspace": _Q54_CLIENT_SLOT_WORKSPACE}
    stage_coefficients = {stage: 2 * mib * towers for stage, towers in stage_towers.items()}
    stage_coefficients["qkv_dense"] += qkv_input_towers * mib
    stage_coefficients["repack"] += QKV_TOWERS * mib + (32 + 4) * _SLOT_BYTES
    stage_coefficients["output_dense"] += CONTEXT_TOWERS * mib
    # One encoded plaintext at most; generic arithmetic/encoding scratch
    # remains in the shared evaluator allowance.
    stage_coefficients["tail_rms"] += RESIDUAL_TOWERS * mib
    if compact48:
        # The logical source stays live while the previous physical rotation
        # and its replacement coexist. Chains retire intermediates one by one.
        for stage, towers in (("input_rms", Q), ("repack", QKV_TOWERS),
                              ("attention_with_coowners", SCORE_TOWERS), ("tail_rms", RESIDUAL_TOWERS)):
            stage_coefficients[stage] += 2 * towers * mib
    tail_coefficients = {stage: 2 * mib * towers for stage, towers in tail_towers.items()}
    tail_coefficients["dense"] += tail_control.RMS_TOWERS * mib
    tail_coefficients["silu"] += 9 * mib
    # Append uses the existing coefficient writer's 4 KiB stack block;
    # replay/preverify reuse one 4 KiB block after all native keys retire.
    reply_buffers = {"append_codec": 4096, "replay_codec": 4096, "spool_stdio": 0}
    stage_coefficients["tail_mlp"] = max(
        *tail_coefficients.values(), tail_coefficients["internal_pair"] + reply_buffers["append_codec"],
        reply_buffers["replay_codec"],
    )
    # OpenFHE PKERNS::Encrypt takes a by-value DCRT plaintext while the
    # client's original remains live. At a*s + ns*e, a, e, both products
    # and the sum coexist with both plaintexts and the secret.
    client_encrypt_bytes = {
        "source": (3 + 5) * Q * mib,
        # The reduced-level branch also clones the short secret.
        "skip": (Q + (2 + 5 + 1) * RESIDUAL_TOWERS) * mib,
    }
    evaluation_owners = {
        "installed_keys": max(counts) * key,
        "key_import_or_hybrid_scratch": key,
        "evaluator_arithmetic_scratch": CONTINUATION_ARITHMETIC_SCRATCH,
        "evaluator_live_coefficients": max(stage_coefficients.values()),
        # Charge full overlap: the writer can begin another source while
        # the evaluator still owns a previous phase's coefficients/keys.
        "client_ingress_encryption": max(client_encrypt_bytes.values()),
        "client_streamed_ciphertext": 2 * Q * mib,
    }
    concurrent = {
        # Client emits each key before source; evaluator can ingest a key
        # while the client generates the next, before installing any stage.
        "key_ingress": 2 * key + 512 * mib,
        "evaluation": sum(evaluation_owners.values()),
        # The Q54 secret stays live through all six decodes. At Q10
        # DecryptCore holds the short secret, its power, the accumulator,
        # and one working ciphertext polynomial. Leave separate room for
        # CRT big integers, CKKS FFT scratch and native allocator overhead.
        "client_reply_decode": 75_497_520 + (54 + 20 + 40 + 128) * mib + 4 * _CLIENT_PIN[0],
    }
    # Native admission holds both the exact read buffer and stream's copy
    # while decoding. Also charge a full parent/writer copy concurrently.
    plan_copies = dict.fromkeys(("parent_payload", "native_read_buffer", "native_stream", "decoded_tables"), clear_bytes)
    allowances = {
        "plan_copies": sum(plan_copies.values()),
        "decoded_plan_metadata": mib,
        "client_fixture_copies": 3 * _CLIENT_PIN[0],
        "binding_metadata": 16_384,
        "ciphertext_spool_cache": spool_bytes,  # Conservative full-file cache, even after cache-release hints.
    }
    memory = refresh_memory_quote(sum(common.values()) + max(concurrent.values()), sum(allowances.values()))
    memory["launch_available_bytes"] = max(
        CONTINUATION_LAUNCH_FLOOR, memory["launch_available_bytes"] + KEY_SPOOL_CACHE_ALLOWANCE,
    )
    quote = {
        "scope": "conditional generated admission estimate; no native allocation measured",
        "stage_towers": stage_towers, "stage_coefficient_bytes": stage_coefficients,
        "tail_towers": tail_towers, "tail_coefficient_bytes": tail_coefficients,
        "kv_spool_prefixes": [(prefix, prefix + 1) for _, prefix in TWO_DECODE_SHAPES[:-1]],
        "key_spool": keys, "ciphertext_spool_bytes": spool_bytes, "ciphertext_spools": ciphertext_spools,
        "ciphertext_spool_live_peak": ciphertext_spool_live_peak, "reply_buffers": reply_buffers,
        "disk_bytes": disk, "conservative_disk_bytes": conservative_disk,
        "minimum_scratch_disk_bytes": TRAINED_LIVE_SCRATCH_FLOOR,
        "common_bytes": common, "concurrent_stage_bytes": concurrent, "allowance_bytes": allowances,
        "client_encrypt_bytes": client_encrypt_bytes, "evaluation_owners": evaluation_owners,
        "plan_copy_bytes": plan_copies,
        "memory": memory,
    }
    if k4:
        quote["eager_stage_towers"] = logical_stage_towers
        quote["refined_owner_bounds"] = {"input_rms": rms_bound, "attention_with_coowners": attention_bound}
    return quote


_Q54_DELAYED_TAIL_SPOOL_EVENTS = (
    "seal_residual", "append_borrowed_residual", "tail_close_residual", "append_terminal_pair",
)
_Q54_DELAYED_SPOOL_EVENTS = (
    ("seal_raw_kv", *_Q54_DELAYED_TAIL_SPOOL_EVENTS),
    ("restore_close_raw_kv", "seal_raw_kv", *_Q54_DELAYED_TAIL_SPOOL_EVENTS),
    ("restore_close_raw_kv", "discard_final_kv", *_Q54_DELAYED_TAIL_SPOOL_EVENTS),
)
# Two additional 512 KiB pipe queues, plus room for both bounded relay
# buffers and pacer metadata. Reserve the full increment before preparation.
_Q54_WAN_PIPE_EXTRA_BYTES = 2 << 20
_Q54_WAN_ROLES = ("client", "evaluator")
# Mode 8 forward: 317 admission/epoch bytes, 9 keys (296 MiB + 72 bytes
# each), and 3 source/skip pairs (2 MiB × (54 + 20) + 16 + 66 bytes).
# Reverse: 351 offer/ACK bytes, 3 reply triples (2 MiB × (20 + 10 + 2)
# + 24 bytes), and a 55-byte transcript.
_Q54_WAN_DIRECTED_BYTES = {"client->evaluator": 3_258_975_419, "evaluator->client": 201_327_070}


def _delayed_comparison_buffers():
    phases = len(MIXED_PHASES)
    return {
        "ideal_terminals": phases * 2 * _SLOT_BYTES,
        "delayed_clear_terminals": phases * 2 * _SLOT_BYTES,
        "residual_center_and_enclosure": phases * 3 * _SLOT_BYTES,
        # One phase at a time: finite masks, terminal errors/norms and
        # residual padding/interval scratch. Reply array views borrow the frame.
        "phase_assessment_workspace": 256 << 10,
        "aggregate_diagnostics_workspace": _Q54_DIAGNOSTIC_REPORT_WORKSPACE,
    }


def _delayed_preparation_quote(*, wan=False, rms_rescale=1):
    """Price the generated CPU preparation before constructing any operand."""
    mib = 1 << 20
    # Projection serialization holds matrices, diagonals, temporary encoded
    # bytes and the joined table. Allow another table for RoPE/audit temporaries.
    largest_table = max(rows for rows, _ in TWO_DECODE_SHAPES) * 2 * TILE_WIDTH**2 * 8
    k4 = rms_rescale == 4
    clear_bytes = _RESCALED_RMS_CLEAR_BYTES if k4 else _CLEAR_BYTES
    # Charge accumulated wire parts in all phases, including the tail join.
    # During replay those parts still coexist with the full immutable wire.
    retained = _delayed_comparison_buffers()
    stages = {
        "candidate_encoding": {"wire_parts": clear_bytes, "projection_temporaries": 5 * largest_table},
        "candidate_join": {"wire_parts": clear_bytes, "full_wire": clear_bytes},
        "reference_replay": {
            "wire_parts": clear_bytes, "full_wire": clear_bytes,
            # Interval endpoints across an entire program, record copies,
            # remapped dense arrays, exact arithmetic and parity scratch.
            "packed_replay_workspace": 32 * mib,
            "ideal_enclosure_workspace": 16 * mib,
            "comparison_buffers": sum(retained.values()),
            # Other replay's midpoint/box arrays and original fourfold terminals.
            "temporary_references": retained["residual_center_and_enclosure"] + 2 * retained["ideal_terminals"],
            "fixture_and_source_slots": 2 * _CLIENT_PIN[0],
        },
    }
    if k4:
        # Replays retain both endpoints for all SSA values, including inputs.
        # Charge another full set for the larger refined graph in addition to
        # the generic record, remap and arithmetic workspace above.
        max_ssa = max(operations + inputs for operations, _, inputs in _K4_PACKED_GEOMETRY)
        stages["reference_replay"]["refined_interval_values"] = max_ssa * 2 * _SLOT_BYTES
        # Offline comparison retains the sealed split alongside its clear candidate.
        stages["reference_replay"]["sealed_provider"] = _RESCALED_RMS_PROVIDER_PIN[0]
        stages["provider_split"] = {
            "wire_parts": clear_bytes, "full_wire": clear_bytes,
            "sealed_provider": _RESCALED_RMS_PROVIDER_PIN[0], "fixture_and_source_slots": 2 * _CLIENT_PIN[0],
        }
    # Generated FP32 operands, snapshots for binding and hashing, random
    # input/weight temporaries and the digest's largest contiguous byte copy.
    staging = 16 * mib
    peak = staging + max(sum(buffers.values()) for buffers in stages.values())
    rss_basis = GENERATED_PLAN_RSS_BYTES + (_Q54_WAN_PIPE_EXTRA_BYTES if wan else 0)
    return {"operand_staging_bytes": staging, "stage_bytes": stages,
            "memory": refresh_memory_quote(rss_basis, peak)}


def _delayed_live_memory_prequote(*, wan=False):
    """Reviewed generated Mode 8 budget, bound to the computed quote before replay."""
    transport_extra = _Q54_WAN_PIPE_EXTRA_BYTES if wan else 0
    memory = refresh_memory_quote(5_624_561_664 + transport_extra, 822_366_184)
    memory["launch_available_bytes"] = 9_384_099_344 + transport_extra * 5 // 4
    return memory


def _delayed_attention_quote(candidate, *, phase_events=_Q54_DELAYED_SPOOL_EVENTS, assessment_bytes=0, wan=False):
    """Price disk, reply staging and comparison for the private generated Mode 8 run."""
    if phase_events != _Q54_DELAYED_SPOOL_EVENTS:
        raise ValueError("generated Q54 delayed spool cadence has unpriced overlap or retirement drift")
    if type(assessment_bytes) is not int or assessment_bytes < 0:
        raise ValueError("generated Q54 delayed assessment bytes must be nonnegative")

    # Mode 8 deep-copies canonical steps into one remapped plan per phase,
    # shared by both heads and output accumulation. Bound the copied payload
    # from each packed program: a u16 count, six-byte headers, then coefficients.
    operations = 136
    packed_header_bytes = 2 + operations * 6
    if len(candidate.phases) != len(phase_events):
        raise ValueError("generated Q54 delayed attention remap has unpriced geometry")
    for _, _, _, program, _ in candidate.phases:
        if (not packed_header_bytes <= len(program) <= packed_header_bytes + 491_664
                or unpack_from("<H", program)[0] != operations):
            raise ValueError("generated Q54 delayed attention remap has unpriced geometry")

    return _delayed_spool_quote(_sealed_continuation_quote(candidate), phase_events, assessment_bytes, wan=wan)


def _delayed_spool_layout():
    frame_bytes = _q54_ciphertext_frame_bytes
    raw_kv = frame_bytes(QKV_TOWERS) + frame_bytes(VALUE_TOWERS + 1)
    reply_frames = tuple(map(frame_bytes, (RESIDUAL_TOWERS, tail_control.RMS_TOWERS, tail_control.TERMINAL_TOWERS)))
    return reply_frames, {
        "raw_kv": raw_kv, "residual": reply_frames[0], "replies": len(TWO_DECODE_SHAPES) * sum(reply_frames),
    }


def _delayed_spool_quote(sealed, phase_events, assessment_bytes, *, wan, rms_rescale=1, parser_extra=0):
    k4 = rms_rescale == 4
    reply_frames, spools = _delayed_spool_layout()
    mib = 1 << 20
    raw_value_towers = VALUE_TOWERS + 1
    raw_pair_towers = QKV_TOWERS + raw_value_towers  # K44/2 + V25/2, each with two polynomials.
    raw_kv = spools["raw_kv"]
    # Restore overlaps the two reduced queries and both raw appends. The
    # prefix drops overlap the same queries, both originals and either
    # the K clone or the reduced K plus the V clone. Both originals retire
    # before attention key import. These owners fit the existing repack
    # coefficient reservation; codec/drop scratch uses the existing allowance.
    raw_restore_towers = 2 * SCORE_TOWERS + 2 * raw_pair_towers
    raw_clone_towers = 2 * SCORE_TOWERS + raw_pair_towers + max(QKV_TOWERS, SCORE_TOWERS + raw_value_towers)
    if 2 * mib * max(raw_restore_towers, raw_clone_towers) > sealed["stage_coefficient_bytes"]["repack"]:
        raise ValueError("generated Q54 delayed raw KV exceeds the repack coefficient reservation")
    residual, rms, terminal = reply_frames
    # Custody closes the old KV file before the next seal. A borrowed Q20
    # reply adds bytes to ReplySpool without consuming the sealed skip copy.
    # The tail closes that copy before appending Q10 and Q2.
    deltas = {
        "restore_close_raw_kv": -raw_kv,
        "seal_raw_kv": raw_kv,
        "discard_final_kv": 0,
        "seal_residual": residual,
        "append_borrowed_residual": residual,
        "tail_close_residual": -residual,
        "append_terminal_pair": rms + terminal,
    }
    live = 0
    live_by_phase = []
    for (_, prefix), events in zip(TWO_DECODE_SHAPES, phase_events, strict=True):
        checkpoints = {"phase_entry": live}
        for event in events:
            live += deltas[event]
            checkpoints[event] = live
        live_by_phase.append({"prefix": prefix, "live_bytes": checkpoints})
    live_peak = max(max(row["live_bytes"].values()) for row in live_by_phase)
    replies = spools["replies"]
    # Disk depends on the enforced close-before-reuse cadence. Retain the
    # full-file cache allowance across categories regardless of that cadence.
    cache_bytes = sum(spools.values())
    artifacts = {
        "keys": sealed["key_spool"]["coefficient_bytes_on_disk"],
        "provider_plan": (_RESCALED_RMS_PROVIDER_PIN if k4 else _PROVIDER_PIN)[0],
        "client_fixture": _CLIENT_PIN[0],
    }
    disk = sum(artifacts.values()) + live_peak
    conservative_disk = disk - artifacts["provider_plan"] + (_RESCALED_RMS_CLEAR_BYTES if k4 else _CLEAR_BYTES)
    if conservative_disk > TRAINED_LIVE_SCRATCH_FLOOR:
        raise ValueError("generated Q54 delayed scratch estimate exceeds the 3 GiB floor")

    numeric_bytes, result_bytes = _q54_result_layout(_GENERATED_Q54_DELAYED_ATTENTION_MODE)
    staging = _q54_reply_staging(result_bytes, assessment_bytes)
    if sum(staging.values()) > sealed["common_bytes"]["client_slot_workspace"]:
        raise ValueError("generated Q54 delayed role buffers exceed the quoted allowances")
    comparison = _delayed_comparison_buffers()
    # All nine raw frames survive commit and EOF, then decode one at a time.
    # Charge one Q20, DecryptCore's four working polynomials, the full secret,
    # and the shared CRT/FFT allowance.
    decode = {
        "raw_frames": replies,
        "secret": Q * mib,
        "decoded_ciphertext": residual - 8,
        "decrypt_core": 4 * RESIDUAL_TOWERS * mib,
        "crt_fft_and_allocator": 128 * mib,
    }
    # Include the copied coefficients, step vector capacity and remap metadata.
    allowances = dict(sealed["allowance_bytes"], ciphertext_spool_cache=cache_bytes,
                      delayed_attention_remap=mib,
                      delayed_comparison_workspace=sum(comparison.values()))
    if k4:
        allowances["refined_parser_subprogram_buffers"] = parser_extra
    # The fixture is already charged by the sealed quote. The comparison's
    # terminals, residual boxes and assessment work overlap role staging.
    concurrent = dict(sealed["concurrent_stage_bytes"], client_reply_decode=sum(decode.values()) + 4 * _CLIENT_PIN[0])
    common = dict(sealed["common_bytes"])
    if wan:
        common["pipe_buffers"] += _Q54_WAN_PIPE_EXTRA_BYTES
    memory = refresh_memory_quote(sum(common.values()) + max(concurrent.values()), sum(allowances.values()))
    # Keep the existing floor and add the margin on the incremental
    # allowances, even where the calculated peak fits inside that floor.
    extra = memory["estimated_peak_bytes"] - sealed["memory"]["estimated_peak_bytes"]
    memory["launch_available_bytes"] = max(
        CONTINUATION_LAUNCH_FLOOR + extra, memory["launch_available_bytes"] + KEY_SPOOL_CACHE_ALLOWANCE,
    )
    quote = {
        "scope": "private generated selector 8 benchmark; supervised admission estimate",
        "key_spool": sealed["key_spool"],
        "reply_frame_count": len(phase_events) * len(reply_frames),
        "reply_frame_bytes": reply_frames,
        "ciphertext_spools": spools,
        "ciphertext_spool_phases": live_by_phase,
        "ciphertext_spool_live_peak": live_peak,
        "reply_buffers": sealed["reply_buffers"],
        "allowance_bytes": allowances,
        "disk_artifact_bytes": artifacts,
        "disk_bytes": disk,
        "conservative_disk_bytes": conservative_disk,
        "minimum_scratch_disk_bytes": TRAINED_LIVE_SCRATCH_FLOOR,
        "client_numeric_bytes": numeric_bytes,
        "client_result_bytes": result_bytes,
        "client_reply_staging_bytes": staging,
        "client_slot_workspace_bytes": sealed["common_bytes"]["client_slot_workspace"],
        "client_comparison_bytes": comparison,
        "client_reply_decode_bytes": decode,
        "common_bytes": common,
        "preparation": _delayed_preparation_quote(wan=wan, rms_rescale=4) if k4 else _delayed_preparation_quote(wan=wan),
        "memory": memory,
    }
    if k4:
        quote["raw_kv_owner_towers"] = {"restore_append": raw_restore_towers, "prefix_drop": raw_clone_towers}
    return quote


def _k4_phase_pricing(candidate):
    """Derive a byte census from the same parts that passed sealing."""
    if len(candidate.quotes) != len(TWO_DECODE_SHAPES):
        raise ValueError("generated Q54 K4 phase quote count differs")
    phases = []
    for (rows, prefix), (_, norm, qkv, attention, skip), quoted in zip(
        TWO_DECODE_SHAPES, candidate.phases, candidate.quotes, strict=True,
    ):
        if ((quoted["rows"], quoted["prefix"], quoted["rms_bytes"], quoted["qkv_bytes"], quoted["skip_bytes"])
                != (rows, prefix, len(norm), len(qkv), len(skip))):
            raise ValueError("generated Q54 K4 phase quote geometry differs")
        programs = {}
        inputs = ((Q,), (SCORE_TOWERS, SCORE_TOWERS, VALUE_TOWERS))
        limits = ((_RMS_OPERATIONS, _RMS_LIVE_TOWERS), (_ATTENTION_OPERATIONS, _ATTENTION_LIVE_TOWERS))
        for label, program, (count, size, input_count), towers, output, (op_cap, tower_cap) in zip(
            ("input_norm", "attention"), (norm, attention), _K4_PACKED_GEOMETRY, inputs,
            (RMS_TOWERS, CONTEXT_TOWERS), limits, strict=True,
        ):
            if len(program) != size or unpack_from("<H", program)[0] != count or len(towers) != input_count:
                raise ValueError("generated Q54 K4 packed program geometry differs")
            parsed = _packed_admission(
                program, f"Q54 K4 {label}", towers, output, operation_cap=op_cap, tower_cap=tower_cap,
                retained_values=2 if label == "attention" else 0,
            )
            if parsed != quoted[label]:
                raise ValueError("generated Q54 K4 packed phase quote differs")
            programs[label] = {
                "operations": count, "ssa_values": count + input_count,
                "packed_bytes": size, "coefficient_bytes": size - 2 - 6 * count,
                "sha256": parsed["sha256"],
            }
        phases.append({"rows": rows, "prefix": prefix, **programs})
    if candidate.tail_ownership != _tail_ownership_model(candidate.tail_plan, candidate.quotes):
        raise ValueError("generated Q54 K4 tail ownership quote differs")
    return phases


def _k4_delayed_memory_prequote(*, wan, compact48=False):
    """Independent budget pin; not an admission grant."""
    if type(compact48) is not bool or (compact48 and wan):
        raise ValueError("compact48 requires local generated K4")
    transport_extra = _Q54_WAN_PIPE_EXTRA_BYTES if wan else 0
    basis = 5_425_332_224 if compact48 else 5_624_561_664
    memory = refresh_memory_quote(basis + transport_extra, 822_634_992)
    memory["launch_available_bytes"] = 9_385_903_339 + transport_extra * 5 // 4
    return memory


def _generated_k4_continuation_quote(candidate, *, wan=False, assessment_bytes=0,
                                    phase_events=_Q54_DELAYED_SPOOL_EVENTS):
    return _generated_k4_split_and_quote(
        candidate, wan=wan, assessment_bytes=assessment_bytes, phase_events=phase_events,
    )[2]


def _generated_k4_split_and_quote(candidate, *, wan=False, assessment_bytes=0, compact48=False,
                                  phase_events=_Q54_DELAYED_SPOOL_EVENTS):
    """Seal and price the same generated clear candidate."""
    if type(wan) is not bool:
        raise ValueError("generated Q54 K4 WAN selection requires a boolean")
    if phase_events != _Q54_DELAYED_SPOOL_EVENTS:
        raise ValueError("generated Q54 K4 delayed spool cadence differs")
    _, result_bytes = _q54_result_layout(_GENERATED_Q54_DELAYED_ATTENTION_MODE)
    if (type(assessment_bytes) is not int or assessment_bytes < 0
            or sum(_q54_reply_staging(result_bytes, assessment_bytes).values()) > _Q54_CLIENT_SLOT_WORKSPACE):
        raise ValueError("generated Q54 K4 assessment exceeds the quoted slot workspace")
    prequote = _k4_delayed_memory_prequote(wan=wan, compact48=compact48)
    # Checks clear SHA, exact phase boundaries, and both sealed payload pins.
    provider, fixture = _split_generated_candidate(candidate, rms_rescale=4, compact48=compact48)
    phases = _k4_phase_pricing(candidate)
    mib = 1 << 20
    # The refined parser fixture extracts and streams one subprogram at a
    # time. Decoded coefficient vectors already occupy the full table budget.
    parser_extra = 2 * max(phase[arm]["packed_bytes"] for phase in phases for arm in ("input_norm", "attention"))
    # Reserve a possible deep copy per phase, both heads sharing it. Include
    # step vector capacity/growth and use, tower, order, and cut arrays. Bound
    # their storage without borrowing the legacy remapper's 139-entry arrays.
    remap_bytes = 0
    for phase in phases:
        att = phase["attention"]
        capacity = 1 << (att["operations"] - 1).bit_length()
        remap_bytes += att["coefficient_bytes"] + 2 * capacity * 64 + att["ssa_values"] * 64
    if remap_bytes > mib:
        raise ValueError("generated Q54 K4 remap exceeds the quoted allowance")
    sealed = _sealed_owner_quote(candidate, rms_rescale=4, compact48=compact48)
    quote = _delayed_spool_quote(sealed, phase_events, assessment_bytes, wan=wan, rms_rescale=4,
                                 parser_extra=parser_extra)
    if quote["memory"] != prequote or any(
        quote["preparation"]["memory"][key] > quote["memory"][key]
        for key in ("launch_available_bytes", "host_reserve_bytes", "estimated_peak_bytes")
    ):
        raise ValueError("generated Q54 K4 quote differs from offline prequote or does not cover preparation")
    if compact48:
        return provider, fixture, dict(
            quote, scope="offline compact48 K4 local estimate only; no role admission",
            pins={"operand_sha256": _GENERATED_OPERAND, "clear_sha256": _RESCALED_RMS_CLEAR_PLAN,
                  "clear_bytes": _RESCALED_RMS_CLEAR_BYTES, "provider": _COMPACT48_PROVIDER_PIN, "fixture": _CLIENT_PIN},
            phases=phases, remap_byte_bound=remap_bytes, evaluation_owners=sealed["evaluation_owners"],
            stage_coefficient_bytes=sealed["stage_coefficient_bytes"],
            unpriced=("native allocator and key-switch scratch high-water", "physical filesystem overhead"),
        )
    # A hypothetical role pair with the same ingress and reply frames as
    # Mode 8; local artifacts, compute and latency are outside the rate floor.
    links = dict(_Q54_WAN_DIRECTED_BYTES)
    transport = {"scope": "Mode 8 wire-shape estimate; no K4 traffic measured",
                 "directed_bytes": links, "total_bytes": sum(links.values())}
    if wan:
        transport.update(
            conditions=BENCHMARK_WAN.to_spec(),
            minimum_transfer_seconds=max(
                size * 8 / (1_000_000 * min(BENCHMARK_WAN.access(source).upload_mbps,
                                           BENCHMARK_WAN.access(destination).download_mbps))
                for link, size in links.items() for source, destination in (link.split("->"),)
            ),
        )
    quote = dict(
        quote, scope="offline generated K4 PRE64 estimate only; no role admission", phases=phases,
        pins={"operand_sha256": _GENERATED_OPERAND, "clear_sha256": _RESCALED_RMS_CLEAR_PLAN,
              "clear_bytes": _RESCALED_RMS_CLEAR_BYTES, "provider": _RESCALED_RMS_PROVIDER_PIN, "fixture": _CLIENT_PIN},
        stage_towers=sealed["stage_towers"], stage_coefficient_bytes=sealed["stage_coefficient_bytes"],
        eager_stage_towers=sealed["eager_stage_towers"], refined_owner_bounds=sealed["refined_owner_bounds"],
        plan_copy_bytes=sealed["plan_copy_bytes"], remap_byte_bound=remap_bytes, transport=transport,
        headroom={
            "sampled_rss_cap_minus_estimated_peak_bytes": REFRESH_RSS_CAP - quote["memory"]["estimated_peak_bytes"],
            "scratch_floor_minus_conservative_disk_bytes": (
                quote["minimum_scratch_disk_bytes"] - quote["conservative_disk_bytes"]
            ),
            "launch_available_increase_over_mode8_bytes": (
                quote["memory"]["launch_available_bytes"] - _delayed_live_memory_prequote(wan=wan)["launch_available_bytes"]
            ),
        },
        unpriced=(
            "K4 sealed native parser, remap implementation and allocator high-water; legacy 72/136 paths refuse K4",
            "K4 encrypted arithmetic/alignment, rotations, key switching and observed scratch/RSS",
            "K4 runtime spool custody, encrypted numeric parity, and any changed role framing or transport latency",
            "filesystem metadata and physical spool I/O timing",
        ),
    )
    return provider, fixture, quote


def generated_k4_continuation_quote(*, wan=False, assessment_bytes=0):
    """Return only the offline estimate for the pinned generated K4 split."""
    candidate = _checked_generated_candidate(*_generated_composition_operands(), rms_rescale=4)
    return _generated_k4_continuation_quote(candidate, wan=wan, assessment_bytes=assessment_bytes)


def compact48_k4_estimate():
    """Local projection of the pinned generated K4 workload onto HYBRID3."""
    candidate = _checked_generated_candidate(*_generated_composition_operands(), rms_rescale=4)
    return _generated_k4_split_and_quote(candidate, compact48=True)[2]


def generated_sealed_continuation():
    """Return the dormant provider plan, separate client fixture and conditional quote."""
    candidate = _checked_generated_candidate(*_generated_composition_operands())
    return (*_split_generated_candidate(candidate), _sealed_continuation_quote(candidate))


def generated_composition(*, tail_profile=None):
    """Replay shared Q54 attention → pre64 RMS → MLP on generated CPU slots."""
    staged, binding, skip = _generated_composition_operands()
    serialized = serialize_candidate(staged, binding, skip, tail_profile=tail_profile)
    return _composed_clear(staged, binding, skip, serialized, tail_profile=tail_profile)


def _generated_q54_reference(staged, binding):
    phases = enclose_fixed_tail(staged, binding)
    if tuple((phase.prefix, phase.rows) for phase in phases) != MIXED_PHASES:
        raise ValueError("generated Q54 reference phase order differs")
    gamma, weights = (np.asarray(value, dtype=np.float64) for value in staged[4:6])
    return tuple(tail_control._oracle(_packed_rows(phase.residual, phase.rows), gamma, weights,
                                      active_rows=phase.rows)[0] for phase in phases)


def _generated_q54_report(slots, reference):
    if slots.shape != (24_576,) or slots.dtype.str != "<f8" or not np.isfinite(slots).all():
        raise ValueError("invalid generated Q54 result slots")
    phases = [
        {"prefix": prefix, "rows": rows,
         **_terminal_metrics(actual, expected, rows, encrypted=True)}
        for (prefix, rows), actual, expected in zip(
            MIXED_PHASES, slots.reshape(3, 2, SLOTS), reference, strict=True,
        )
    ]
    return {
        "scope": "standalone encrypted generated Q54 4/1/1 continuation",
        "provider_plan_sha256": _PROVIDER_PIN[1],
        "client_fixture_sha256": _CLIENT_PIN[1],
        "operand_sha256": _GENERATED_OPERAND,
        "rms_target": tail_control.RELATIVE_TARGET,
        "mlp_target": tail_control.CONTEXT_CKKS_ATOL,
        "checked_terminal_slots": sum(phase["checked_terminal_slots"] for phase in phases),
        "numeric_pass": all(phase["numeric_pass"] for phase in phases),
        "phases": phases,
    }


def _fresh_tail_diagnostics(slots, ideal, clear):
    """Aggregate terminal errors; caller has already checked all slots."""
    diagnostics = []
    for (prefix, rows), actual, ideal_phase, clear_phase in zip(
        MIXED_PHASES, slots.reshape(3, 2, SLOTS), ideal, clear, strict=True,
    ):
        phase = {"prefix": prefix, "rows": rows}
        for label, expected in (("against_ideal", ideal_phase), ("against_clear", clear_phase)):
            phase[label] = {
                kind: error_components(value, target, rows=rows, split_padding=True)
                for kind, value, target in zip(("rms", "mlp"), actual, expected, strict=True)
            }
        diagnostics.append(phase)
    return diagnostics


def _q54_decode_comparison(trailer, terminal_errors, *, fourfold=False, compact48=False):
    """Validate ordered native metadata and pair it with existing clear padding RMS."""
    if len(trailer) != _Q54_DIAGNOSTIC_BYTES:
        raise ValueError("wrong generated Q54 decode diagnostic trailer size")
    bits = 48 if compact48 else SCALE_BITS
    phases = []
    for index, (scale, log_error, version, phase, terminal, level) in enumerate(
        _Q54_DIAGNOSTIC_RECORD.iter_unpack(trailer),
    ):
        expected_phase, expected_terminal = divmod(index, 2)
        if (version, phase, terminal, level) != (1, expected_phase, expected_terminal, Q - (10, 2)[expected_terminal]):
            raise ValueError("wrong generated Q54 decode diagnostic version, order or level")
        # Native ingress checks exact level scale; the supervisor checks the
        # public schedule envelope around the selected nominal scale.
        if not abs(scale / 2.0**bits - 1) < 1e-4 or not bits - 1074 <= log_error <= bits + 1023:
            raise ValueError("invalid generated Q54 decode diagnostic scale or log error")
        if terminal == 0:
            errors = terminal_errors[phase]
            phases.append({"prefix": errors["prefix"], "rows": errors["rows"]})
        kind = ("rms", "mlp")[terminal]
        padding = terminal_errors[phase]["against_clear"][kind]
        complex_proxy = 2.0**(log_error - bits)
        phases[-1][kind] = {
            "level": level,
            "actual_scale": scale,
            "log_error": log_error,
            "rounded_complex_slot_proxy": complex_proxy,
            "estimated_injected_real_slot_rms": np.ldexp(complex_proxy / np.sqrt(2), -2 if fourfold and terminal else 0),
            "padding_inactive_neighbors_rms": padding["padding_inactive_neighbors"]["rms"],
            "padding_columns_4_to_31_rms": padding["padding_columns_4_to_31"]["rms"],
        }
    return {"version": 1, "phases": phases}


def _require_empty_q54_scratch(scratch_fd, mode):
    with os.scandir(scratch_fd) as entries:
        if next(entries, None) is not None:
            raise ValueError(f"generated Q54 {mode} scratch is not empty")


def _read_generated_q54_fixture(path, pin=_CLIENT_PIN):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb", buffering=0) as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size != pin[0]:
            raise ValueError("generated Q54 client fixture size or type differs")
        fixture = stream.read(pin[0] + 1)
    return _require_generated_payload(fixture, pin, "client fixture")


_Q54_ROTATION_PARITY_WORKSPACE = 256 << 20
# One clear phase at a time: up to 123 rounded 32 KiB SSA values, record
# decoding/remapping, transformed O/up tables, padding and diagnostic scratch.
# Native transforms reuse the parsed tables and existing request slot vector.
_Q54_FOURFOLD_CLEAR_WORKSPACE = 8 << 20
_Q54_FOURFOLD_SLOT_WORKSPACE = (256 << 10) + 3 * _Q54_DIAGNOSTIC_BYTES + _Q54_DIAGNOSTIC_REPORT_WORKSPACE
# Sequential replays retain the first 192 KiB of terminals, and the rewritten
# admission briefly joins a <1 MiB attention program (two joined copies at peak).
_Q54_EARLY_VALUE_WORKSPACE = 2 << 20


def _q54_pipe_wan_report(sample):
    from pllm.metrics.wan import _check_native_sample

    assignments = {role: role for role in _Q54_WAN_ROLES}
    _check_native_sample(sample, BENCHMARK_WAN, assignments)
    links = sample["directed_stream_bytes"]
    if set(links) != _Q54_WAN_DIRECTED_BYTES.keys() or any(size <= 0 for size in links.values()):
        raise ValueError("generated Q54 pipe WAN requires positive counts on exactly both directed links")
    if links != _Q54_WAN_DIRECTED_BYTES:
        raise ValueError("generated Q54 pipe WAN counts differ from exact Mode 8 wire lengths")
    parties = sample["parties"]
    return {
        "schema": "pllm.openfhe_q54_pipe_wan.v1",
        "backend": "native-shared-pipe-pacer",
        "enforced": True,
        "conditions": BENCHMARK_WAN.to_spec(),
        "conditions_digest": BENCHMARK_WAN.digest,
        "role_parties": assignments,
        "scope": "rate-admitted encrypted request (including evaluation keys) and encrypted reply over local pipes",
        "excluded": ["local client fixture", "local provider plan", "local decoded result"],
        "latency_emulated": False,
        "elapsed_seconds": sample["elapsed_seconds"],
        "burst_bytes": sample["burst_bytes"],
        "parties": parties,
        "directed_stream_bytes": links,
        "total_stream_bytes": sample["total_stream_bytes"],
        "client_stream_bytes": sample["client_stream_bytes"],
        "conservation": {
            "verified": True,
            "upload_bytes": sum(party["upload"]["admitted_bytes"] for party in parties.values()),
            "download_bytes": sum(party["download"]["admitted_bytes"] for party in parties.values()),
        },
    }


def _run_generated_q54_delayed_comparison(probe, plan_path, scratch_path, *, timeout, wan=False, k4=False,
                                          evaluator_threads=1, compact48=False):
    """Stage a private generated comparison through the gated delayed roles."""
    from examples.benchmarks.openfhe_six_row_comparison import _generated_delayed_comparison

    if type(wan) is not bool:
        raise ValueError("generated Q54 WAN selection requires a boolean")
    if type(k4) is not bool:
        raise ValueError("generated Q54 K4 selection requires a boolean")
    if k4 and wan:
        raise ValueError("generated Q54 K4 delayed comparison requires local transport")
    _check_q54_threads(evaluator_threads, k4=k4)
    if type(compact48) is not bool or (compact48 and (not k4 or evaluator_threads != 1)):
        raise ValueError("compact48 requires serial generated K4")
    if sys.platform != "darwin" or type(timeout) not in (int, float) or not 0 < timeout < float("inf"):
        raise ValueError("generated Q54 benchmark requires Darwin and a positive timeout")
    started = monotonic()
    deadline = started + timeout
    memory = (_k4_delayed_memory_prequote(wan=False, compact48=compact48) if k4
              else _delayed_live_memory_prequote(wan=wan))
    profile = {"k4": True, "evaluator_threads": evaluator_threads} if k4 else {}
    if compact48:
        profile["compact48"] = True

    def measure(resources):
        work_deadline = resources.child_work_deadline(deadline)

        def check_work():
            resources.remaining(work_deadline)
            resources.check(deadline=work_deadline)

        comparison = _generated_delayed_comparison(admitted_memory=memory, check_work=check_work, wan=wan, **profile)
        quote = comparison._delayed_role_quote()
        scratch_floor = quote["minimum_scratch_disk_bytes"]
        with _generated_q54_scratch(scratch_path, resources) as scratch_fd:
            _require_empty_q54_scratch(scratch_fd, "delayed attention")
            role_start = monotonic()
            transport = {"k4": True} if k4 else {}
            if compact48:
                transport["compact48"] = True
            if wan:
                from pllm.runtime.native_wan import SharedPacer

                transport["wan_pacer"] = SharedPacer(BENCHMARK_WAN, _Q54_WAN_ROLES)
            result = _run_generated_q54_roles(
                probe, comparison.fixture, plan_path, scratch_fd, quote=quote, resources=resources,
                deadline=work_deadline, assessment_bytes=0, diagnostics=True, fourfold=True,
                delayed_attention=True, _comparison=comparison, **transport,
            )
            sample = transport["wan_pacer"].snapshot() if wan else None
            # The handoff requires exact EOF and both zero exits. Also verify
            # scratch custody before consuming the private result.
            _require_empty_q54_scratch(scratch_fd, "delayed attention")
            _check_generated_q54_disk(scratch_fd, scratch_floor)
        check_work()
        report = comparison._assess_delayed_result(result)
        if k4:
            report["evaluator_threads"] = quote["evaluator_threads"]
        if wan:
            report["wan_emulation"] = _q54_pipe_wan_report(sample)
        check_work()
        return dict(report, preparation_seconds=role_start - started,
                    elapsed_seconds=monotonic() - role_start, admission_estimate=quote)

    return supervise_ckks_control(measure, memory, deadline=deadline, stage_report=_encode_report)


def run_generated_q54_benchmark(probe, plan_path, fixture_path, scratch_path, *, timeout, fresh_tail=False,
                                diagnostics=False, balanced_mlp=False, rotation_parity=False, fourfold=False,
                                early_value=False):
    """Produce one accepted report; caller supplies the separately staged pinned artifacts."""
    if sys.platform != "darwin" or type(timeout) not in (int, float) or not 0 < timeout < float("inf"):
        raise ValueError("generated Q54 benchmark requires Darwin and a positive timeout")
    _check_q54_mode(fresh_tail, diagnostics, balanced_mlp, rotation_parity, fourfold, early_value)
    started = monotonic()
    deadline = started + timeout
    # Pinned memory components of the existing sealed 4/1/1 quote. No
    # operands are needed for launch admission; reprice below before roles.
    sealed_memory = refresh_memory_quote(5_624_561_664, 690_335_696)
    sealed_memory["launch_available_bytes"] = CONTINUATION_LAUNCH_FLOOR
    admitted_memory = sealed_memory
    scratch_floor = TRAINED_LIVE_SCRATCH_FLOOR
    fixture_pin = (_FRESH_TAIL_FIXTURE_PIN,) if fresh_tail else ()
    role_mode = {"fresh_tail": True} if fresh_tail else {}
    if diagnostics:
        role_mode["diagnostics"] = True
    if balanced_mlp:
        role_mode["balanced_mlp"] = True
    if rotation_parity:
        role_mode["rotation_parity"] = True
        admitted_memory = refresh_memory_quote(
            sealed_memory["rss_basis_bytes"], sealed_memory["payload_allowance_bytes"] + _Q54_ROTATION_PARITY_WORKSPACE,
        )
        admitted_memory["launch_available_bytes"] = max(
            CONTINUATION_LAUNCH_FLOOR, admitted_memory["launch_available_bytes"] + KEY_SPOOL_CACHE_ALLOWANCE,
        )
    if fourfold:
        role_mode["fourfold"] = True
        extra = _Q54_FOURFOLD_CLEAR_WORKSPACE + _Q54_FOURFOLD_SLOT_WORKSPACE
        if early_value:
            role_mode["early_value"] = True
            extra += _Q54_EARLY_VALUE_WORKSPACE
        admitted_memory = refresh_memory_quote(sealed_memory["rss_basis_bytes"],
                                               sealed_memory["payload_allowance_bytes"] + extra)
        admitted_memory["launch_available_bytes"] = max(
            CONTINUATION_LAUNCH_FLOOR, admitted_memory["launch_available_bytes"] + KEY_SPOOL_CACHE_ALLOWANCE,
        )
    scratch_mode = ("early value" if early_value else "fourfold" if fourfold else
                    "rotation parity" if rotation_parity else "diagnostic" if diagnostics else None)
    if fresh_tail:
        # Retain the whole replay/role admission envelope. Charge another
        # 256 KiB for the clear terminals and assessment scratch plus margin.
        extra = _FRESH_TAIL_EXTRA_WORKSPACE
        if diagnostics:
            extra += 3 * _Q54_DIAGNOSTIC_BYTES + _Q54_DIAGNOSTIC_REPORT_WORKSPACE
        admitted_memory = refresh_memory_quote(5_624_561_664, 690_335_696 + extra)
        admitted_memory["launch_available_bytes"] = CONTINUATION_LAUNCH_FLOOR + extra * 5 // 4

    def measure(resources):
        work_deadline = resources.child_work_deadline(deadline)

        def check_work():
            resources.remaining(work_deadline)
            resources.check(deadline=work_deadline)

        with _generated_q54_scratch(scratch_path, resources) as scratch_fd:
            _check_generated_q54_disk(scratch_fd, scratch_floor)
            if scratch_mode:
                _require_empty_q54_scratch(scratch_fd, scratch_mode)
            check_work()
            fixture = _read_generated_q54_fixture(fixture_path, *fixture_pin)
            check_work()
            staged, binding, skip = _generated_composition_operands()
            check_work()
            # Price the existing checked candidate without splitting it into
            # more buffers. Prep is cooperative between CPU-bound calls.
            candidate = _checked_generated_candidate(staged, binding, skip)
            quote = _sealed_continuation_quote(candidate)
            check_work()
            if quote["memory"] != sealed_memory or quote["minimum_scratch_disk_bytes"] != scratch_floor:
                raise ValueError("materialized generated Q54 quote differs from pre-preparation admission")
            if rotation_parity:
                quote["memory"] = admitted_memory
                quote["allowance_bytes"]["rotation_parity_workspace"] = _Q54_ROTATION_PARITY_WORKSPACE
            clear = ()
            if fourfold:
                plan_fd = os.open(plan_path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                try:
                    _check_q54_plan_fd(plan_fd, _PROVIDER_PIN, resources, work_deadline)
                finally:
                    os.close(plan_fd)
                replay_clear = _generated_q54_early_value_clear if early_value else _generated_q54_fourfold_clear
                clear = replay_clear(staged, binding, candidate, fixture)
                quote["memory"] = admitted_memory
                quote["allowance_bytes"]["fourfold_clear_workspace"] = _Q54_FOURFOLD_CLEAR_WORKSPACE
                if early_value:
                    quote["allowance_bytes"]["early_value_workspace"] = _Q54_EARLY_VALUE_WORKSPACE
                quote["common_bytes"]["client_slot_workspace"] += _Q54_FOURFOLD_SLOT_WORKSPACE
                check_work()
            if fresh_tail:
                _, replay_fixture, clear = _fresh_tail_material(staged, binding, candidate, balanced_mlp=balanced_mlp)
                if replay_fixture != fixture:
                    raise ValueError("generated Q54 fresh-tail replay fixture differs")
                check_work()
                quote["memory"] = admitted_memory
                quote["common_bytes"]["client_slot_workspace"] += extra
                key = quote["key_spool"]["coefficient_bytes_on_disk"] // 9
                quote["fresh_tail_native_estimate"] = {
                    "key_stage_counts": [6, 6, 6],
                    "key_spool_coefficient_bytes": 6 * key,
                    "key_spool_read_bytes": 6 * key,
                    "q20_request_coefficient_bytes": 3 * 2 * RESIDUAL_TOWERS * (1 << 20),
                    "residual_and_reply_spool_bytes": sum(quote["ciphertext_spools"][kind]
                                                          for kind in ("residual", "replies")),
                }
                del replay_fixture
            del candidate
            # Charge the separately staged fixture even on a different device.
            for key in ("disk_bytes", "conservative_disk_bytes"):
                quote[key] += len(fixture)
            if quote["conservative_disk_bytes"] > scratch_floor:
                raise ValueError("generated Q54 benchmark artifacts exceed the quoted disk floor")
            reference = _generated_q54_reference(staged, binding)
            if fourfold:
                for (_, rows), actual, expected in zip(MIXED_PHASES, clear, reference, strict=True):
                    _terminal_metrics(actual, expected, rows)
            del staged, binding, skip
            check_work()
            _check_generated_q54_disk(scratch_fd, scratch_floor)
            # One phase at a time: error/padding arrays, masks, norms and report.
            assessment_bytes = sum(phase.nbytes for phase in (*reference, *clear)) + 3 * (2 * _SLOT_BYTES)
            if diagnostics:
                assessment_bytes += _Q54_DIAGNOSTIC_REPORT_WORKSPACE
            role_start = monotonic()
            result = _run_generated_q54_roles(
                probe, fixture, plan_path, scratch_fd, quote=quote, resources=resources,
                deadline=work_deadline, assessment_bytes=assessment_bytes, **role_mode,
            )
            slots, trailer = result if diagnostics else (result, None)
            check_work()
            if fourfold:
                _require_empty_q54_scratch(scratch_fd, scratch_mode)
            report = _generated_q54_report(slots, reference)
            if rotation_parity:
                report["same_operand_rotation_parity"] = True
            if fourfold:
                report.update(
                    scope=("standalone encrypted generated Q54 4/1/1 fourfold carry with early value scaling"
                           if early_value else "standalone encrypted generated Q54 4/1/1 fourfold carry"),
                    terminal_error_components=_fresh_tail_diagnostics(slots, reference, clear),
                )
            if fresh_tail:
                report.update(
                    scope="standalone encrypted generated Q54 4/1/1 fresh tail",
                    provider_plan_sha256=_FRESH_TAIL_PLAN_PIN[1],
                    client_fixture_sha256=_FRESH_TAIL_FIXTURE_PIN[1],
                    clear_candidate_sha256=_CLEAR_PLAN,
                    continuation_tail_sha256=_CONTINUATION_TAIL,
                    terminal_error_components=_fresh_tail_diagnostics(slots, reference, clear),
                )
            if diagnostics:
                report["decode_noise_diagnostics"] = _q54_decode_comparison(
                    trailer, report["terminal_error_components"], fourfold=fourfold,
                )
                if balanced_mlp:
                    report["mlp_balance_exponents"] = {"up": 2, "folded_down": -2}
            if scratch_mode and not fourfold:
                _require_empty_q54_scratch(scratch_fd, scratch_mode)
            _read_generated_q54_fixture(fixture_path, *fixture_pin)
            _check_generated_q54_disk(scratch_fd, scratch_floor)
        check_work()
        return dict(report, preparation_seconds=role_start - started,
                    elapsed_seconds=monotonic() - role_start, admission_estimate=quote)

    return supervise_ckks_control(measure, admitted_memory, deadline=deadline, stage_report=_encode_report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--continuation-pre64", action="store_true", help="opt into the bounded CPU-only tail wire")
    modes.add_argument("--generated-q54-probe", type=Path, help="run only the standalone generated 4/1/1 roles")
    modes.add_argument("--generated-q54-rotation-parity-probe", type=Path,
                       help="require bitwise same-operand parity at the pinned full-fixture rotation")
    modes.add_argument("--generated-q54-fourfold-probe", type=Path,
                       help="carry fourfold O and skip through the pinned full-fixture roles")
    modes.add_argument("--generated-q54-early-value-probe", type=Path,
                       help="use early value scaling with the pinned full fourfold roles")
    modes.add_argument("--generated-q54-fresh-tail-probe", type=Path, help="run the matched generated fresh-tail roles")
    diagnostics = parser.add_mutually_exclusive_group()
    diagnostics.add_argument("--generated-q54-fresh-tail-diagnostics", action="store_true",
                             help="append aggregate REAL decode diagnostics to the generated fresh-tail report")
    diagnostics.add_argument("--generated-q54-fresh-tail-balanced-mlp", action="store_true",
                             help="run fresh-tail diagnostics with compensated up/down scaling")
    parser.add_argument("--provider-plan", type=Path)
    parser.add_argument("--client-fixture", type=Path)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--timeout", type=int)
    args = parser.parse_args()
    if args.generated_q54_fresh_tail_diagnostics and args.generated_q54_fresh_tail_probe is None:
        parser.error("--generated-q54-fresh-tail-diagnostics requires --generated-q54-fresh-tail-probe")
    if args.generated_q54_fresh_tail_balanced_mlp and args.generated_q54_fresh_tail_probe is None:
        parser.error("--generated-q54-fresh-tail-balanced-mlp requires --generated-q54-fresh-tail-probe")
    paths = (args.provider_plan, args.client_fixture, args.scratch)
    early_value = args.generated_q54_early_value_probe is not None
    fourfold = early_value or args.generated_q54_fourfold_probe is not None
    probe = (args.generated_q54_probe or args.generated_q54_fresh_tail_probe or args.generated_q54_rotation_parity_probe
             or args.generated_q54_fourfold_probe or args.generated_q54_early_value_probe)
    if probe is not None:
        if any(path is None for path in paths):
            parser.error("the generated Q54 probe requires --provider-plan, --client-fixture and --scratch")
        report = run_generated_q54_benchmark(
            probe.resolve(), *paths, timeout=2700 if args.timeout is None else args.timeout,
            fresh_tail=args.generated_q54_fresh_tail_probe is not None,
            diagnostics=fourfold or args.generated_q54_fresh_tail_diagnostics or args.generated_q54_fresh_tail_balanced_mlp,
            balanced_mlp=args.generated_q54_fresh_tail_balanced_mlp,
            rotation_parity=args.generated_q54_rotation_parity_probe is not None,
            fourfold=fourfold,
            early_value=early_value,
        )
        sys.stdout.write(report)
        return
    if any(path is not None for path in paths) or args.timeout is not None:
        parser.error("role paths and timeout require a generated Q54 probe selector")
    print(json.dumps(generated_composition(
        tail_profile=TailProfile.CONTINUATION_PRE64 if args.continuation_pre64 else None,
    ), indent=2))


if __name__ == "__main__":
    main()
