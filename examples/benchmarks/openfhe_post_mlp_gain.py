"""Composed gain comparisons on fixed generated post-MLP fixtures."""

import argparse
import json
import os
from enum import Enum
from fractions import Fraction
from hashlib import blake2b, sha256
from math import log2
from pathlib import Path
from struct import unpack_from
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from examples.benchmarks import openfhe_post_mlp_42 as control
from examples.benchmarks.openfhe_ckks_continuation import RoundedArithmetic, _schedule_quote
from examples.benchmarks.openfhe_packed_schedule import PackedSchedule
from examples.benchmarks.openfhe_post_rms_gamma_order import replay
from examples.benchmarks.openfhe_refresh_roles import COMPOSED_GAIN_ARMS
from pllm.runtime.ckks_mlp import _dense_tiles


FIXTURE_SHA256 = "5ec6dd9bd87ae48eb12b79437d0fa5814f30957e78be5de7fd7f6d9a0da5705f"
MIXED_FIXTURE_SHA256 = "9073dc5411b9985365937e80fba18e72d33daebc0ff9976e6faa0bb68b3fd435"
MIXED_PLAN_SHA256 = "141f084e065343f554f678bc8f16a5a7c36a9b41ef15c31577c4ffd8de5d43b0"
_MIXED_GAINS = {"mixed-pre": 16, "mixed-pre64": 64}
_MIXED_PLAN_PINS = {
    16: MIXED_PLAN_SHA256,
    64: "beab5f31a0640a120f2379e240d43338809fcf6afdbdd69fa211a441aa79ac50",
}
_MIXED_PRE64_DECODE_SHA256 = "9c06fc44815520120622fa2b7c62da25d376ce427f57540b589d8dec49adc500"


class _MixedPhase(Enum):
    PREFILL = (0, 4, 4)
    FIRST_DECODE = (1, 5, 1)
    SECOND_DECODE = (2, 6, 1)


class _MixedMode(Enum):
    CLEAR = "clear"
    ENCRYPTED = "encrypted"


class _MixedCriterion(Enum):
    SHAPE = "shape"
    NONFINITE = "nonfinite"
    REFERENCE_PADDING = "reference_padding"
    CLEAR_PADDING = "clear_padding"
    RMS_ROW_RELATIVE = "rms_row_relative"
    RMS_PADDING = "rms_padding"
    MLP_PADDING = "mlp_padding"
    MLP_ALL = "mlp_all"


MIXED_PHASES = tuple(phase.value[1:] for phase in _MixedPhase)
# Exact lines for a supervisor to recognize after child retirement and scratch cleanup.
_MIXED_REFUSAL_LINES = {
    (mode, phase, criterion): (
        f"mixed_terminal_refused {mode.value} {phase.value[0]} {phase.value[1]} {phase.value[2]} {criterion.value}"
    )
    for mode in _MixedMode for phase in _MixedPhase for criterion in _MixedCriterion
    if mode is _MixedMode.CLEAR or criterion is not _MixedCriterion.CLEAR_PADDING
}
MIXED_REFUSAL_ALLOWLIST = frozenset(line.encode("ascii") for line in _MIXED_REFUSAL_LINES.values())


class _MixedTerminalRefused(ValueError):
    def __init__(self, mode, phase, criterion):
        self.key = mode, phase, criterion
        super().__init__(_MIXED_REFUSAL_LINES[self.key])


OPERANDS = (
    "9e3875b2767966f5d98ed508b6fd94a025d5022a9c1816205c3ceeca83d2fde7",
    "80b5d12228c3f16a9c068f30ab5451f730a533a8b86cef4b36f890eae775f0fc",
)
SUFFIX_SHA256 = "33bf3c02b8348545a1e4feb9b032cc377eb0e4650851a24af76f550b4453a121"
# Each arm has identical executable RMS bytes for its two distinct operands.
ARMS = {
    "baseline": (
        None, "5e441e07c5ad688ee438d44277336751ab2b5e7bc9d347489a2113aa464b8da7",
        "6b75000f8ddd6981cc5e63e935590ea57556913e3fc3f881008408520852e482",
        "b3ef1df2044a05d10a8cd7fba8abbbcb38026d20ccb1e2eaab94aa394e67edbb",
    ),
    "pre": (
        5, "5cbee70de3ede69ec74a43a8239a329a2d607a2c1849f30dd0ede8944c68abd6",
        "cd0b23f7fca7b9922e83a589cfa882ed4565712c733e0d183b60404562d296f2",
        "e654832d915a84ddb3a1ea53b7ca2c02089e15a1cff541e95295b4227ce0f53f",
    ),
    "post": (
        21, "007fc565b29f1ff0a385b2176be3500ed854deb405365cc8bf560f5441ad3926",
        "50858b31c3ecc4b46ec8d9ec12318d5b8aa660ca86f127e669bd2060bfb8a762",
        "016ede8a8199c66850fab46efeba5a5f4fb1df755a2ec53f3f67e541588b1c08",
    ),
}
# Clear comparison pins; only pre64 is also bound as a generated live arm.
HIGHER_GAIN_PINS = {
    32: (
        "ccd8e98e3a35c719c3e1f8f8a066899495819060e9d55c65968969e0b6621500",
        "fcab28298ba03a7fd5258d3e424646a249b9721e5ed0e4f41d718757f4ae25a8",
        "359947d5d5b3bca8130290105cac25691a21246b0da7b5a4dbb6cff2fb1a940a",
    ),
    64: (
        "8f47bd02f299b04b7743e9287ef475474d9aac1e16e31ec238e02ca01f680640",
        "c87d1f935399ebbfef0917a7358eca983e1925beaed3b309bd255dbb5a507e81",
        "a92a3b3adca41834fba44df5ad4d20fe7ba02f1964309b35b8d1d122a6fd0faa",
    ),
}
AFFINE_RECORD = 22
SQUARE_RECORD = 5
BABIES = 8
TOWER_PATH = [20, 10, 9, 4, 3, 2]
PAYLOAD_BYTES = {2: 8, 3: 8 * control.SLOTS, 6: 8 * control.SLOTS}


def _records(data, offset, expected_count):
    count, = unpack_from("<H", data, offset)
    if count != expected_count:
        raise ValueError("unexpected packed operation count")
    offset += 2
    records = []
    for _ in range(count):
        opcode, = unpack_from("<H", data, offset)
        end = offset + 6 + PAYLOAD_BYTES.get(opcode, 0)
        records.append(data[offset:end])
        offset = end
    return records, offset


def _gain_steps(gain):
    if type(gain) is not int or gain not in (1, 16, 32, 64):
        raise ValueError("unsupported composed reduction gain")
    return gain.bit_length() - 1


def _continuation_coefficient(coefficient, limit):
    if not np.isfinite(coefficient).all() or np.any(np.abs(coefficient) > limit):
        raise ValueError("unsupported pre64 continuation coefficient")


def _build(records, insert_after, gain, *, continuation=False):
    doublings = _gain_steps(gain)
    valid_insertions = {1: (None,), 16: (SQUARE_RECORD, 21), 32: (SQUARE_RECORD,), 64: (SQUARE_RECORD,)}
    if insert_after not in valid_insertions[gain]:
        raise ValueError("invalid composed reduction gain insertion")
    if continuation and gain != 64:
        raise ValueError("continuation lowering requires pre64")
    schedule = PackedSchedule(control.SLOTS, control.ENTRY_TOWERS, unary=True)
    mapped = [0]
    for index, record in enumerate(records, 1):
        op, left, rhs = unpack_from("<HHH", record)
        value = mapped[left]
        if op == 0:
            result = schedule.add(value, mapped[rhs])
        elif op == 1:
            result = schedule.multiply(value, mapped[rhs])
        elif op == 2:
            coefficient, = unpack_from("<d", record, 6)
            if continuation:
                _continuation_coefficient(coefficient, 6)
                # This profile only admits the three-add split. For |c| > 4,
                # the signed remainder after subtracting 4 is exact binary64.
                if 2 < abs(coefficient) <= 4:
                    raise ValueError("unsupported pre64 continuation scalar coefficient")
                if abs(coefficient) > 4:
                    step = 2.0 if coefficient > 0 else -2.0
                    value = schedule.add_plain(schedule.add_plain(value, step), step)
                    coefficient -= 2 * step
            result = schedule.add_plain(value, coefficient)
        elif op == 3:
            coefficient = np.frombuffer(record, dtype="<f8", offset=6)
            if index == AFFINE_RECORD and doublings:
                coefficient = coefficient / gain
            if continuation:
                _continuation_coefficient(coefficient, 4)
            if continuation and np.any(np.abs(coefficient) > 2):
                half = coefficient / 2
                if not np.array_equal(half * 2, coefficient):
                    raise ValueError("pre64 continuation slot coefficients cannot be halved exactly")
                product = schedule.multiply_plain(value, half)
                result = schedule.add(product, product)
            else:
                result = schedule.multiply_plain(value, coefficient)
        elif op == 4:
            result = schedule.negate(value)
        elif op == 5:
            result = schedule.rotate(value, rhs)
        elif op == 6:
            coefficient = np.frombuffer(record, dtype="<f8", offset=6)
            if continuation:
                _continuation_coefficient(coefficient, 2)
            result = schedule.add_plain(value, coefficient)
        else:
            raise ValueError("unexpected composed gain opcode")
        if index == insert_after:
            for _ in range(doublings):
                result = schedule.add(result, result)
        mapped.append(result)
        if index == 21:
            prefix = schedule.encode(result, output_towers=19)
            prefix_peak = _schedule_quote(schedule, result)["live_towers"]
            prefix_retained = _schedule_quote(schedule, result, retained_inputs=(0,))["live_towers"]
    encoded = schedule.encode(mapped[-1], output_towers=control.RMS_TOWERS)
    quote = _schedule_quote(schedule, mapped[-1])
    original_retained = _schedule_quote(schedule, mapped[-1], retained_inputs=(0,))["live_towers"]
    return encoded, prefix, (prefix_peak, prefix_retained), quote, original_retained


def _domain(source, records, gain, *, active_rows=control.ROWS):
    low, high = map(Fraction, control.REPEATED_CONTROL)
    profile = control.TRAINED_POST_RMS
    epsilon = Fraction(profile.epsilon) * profile.gain**2
    coefficient = 2 / ((high - low) * control.WIDTH)
    offset = (2 * epsilon - high - low) / (high - low)
    affine = AFFINE_RECORD - 1 + _gain_steps(gain)
    shift = affine + 1
    active = np.tile(np.arange(control.STRIDE) < active_rows, control.WIDTH)
    for index, opcode, scalar in ((affine, 3, coefficient / gain), (shift, 6, offset)):
        record = records[index]
        if (unpack_from("<HHH", record) != (opcode, index, 0)
                or not np.array_equal(np.frombuffer(record, dtype="<f8", offset=6), active * float(scalar))):
            raise ValueError("composed gain affine coefficient or epsilon offset drift")
    rows = source.reshape(control.WIDTH, control.STRIDE).T
    if not np.isfinite(rows).all() or np.any(rows[active_rows:]):
        raise ValueError("nonfinite generated residual or nonzero generated residual padding")
    coordinates, energies = [], []
    for row in rows[:active_rows]:
        total = sum(Fraction(float(value))**2 for value in row) * profile.gain**2
        energy = total / control.WIDTH + epsilon
        coordinate = (gain * total) * (coefficient / gain) + offset
        if not low <= energy <= high or coordinate != (2 * energy - high - low) / (high - low):
            raise ValueError("generated energy or conjugated coordinate outside fixed domain")
        coordinates.append(float(coordinate))
        energies.append(energy)
    return shift + 1, np.asarray(coordinates), energies


def _projection_matrices(data):
    """Recover scaled dense weights from the serialized BSGS diagonals."""
    width = control.WIDTH
    features = np.arange(width)
    tables = np.frombuffer(data, dtype="<f8").reshape(3, width, width)
    matrices = np.empty_like(tables)
    for step in range(width):
        giant = step // BABIES * BABIES
        matrices[:, features, (features + step) % width] = tables[:, step, (features + giant) % width]
    return matrices


def _replay_rms(source, records, gain, active_rows):
    affine_output, coordinates, energies = _domain(source, records, gain, active_rows=active_rows)
    values = replay(SimpleNamespace(records=records), source)
    affine = values[affine_output].reshape(control.WIDTH, control.STRIDE)
    error = np.abs(affine[:, :active_rows] - coordinates)
    if not np.isfinite(affine).all() or error.max() > 2**-30 or np.any(affine[:, active_rows:]):
        raise ValueError("rounded affine replay differs from the exact domain coordinate")
    return values, energies, error.max(axis=0)


def _clear_outputs(source, records, silu, matrices, gain):
    values, _, _ = _replay_rms(source, records, gain, control.ROWS)
    rms = values[-1]
    rows = rms.reshape(control.WIDTH, control.STRIDE)[:, :control.ROWS].T
    gate, up = (rows @ weights.T for weights in matrices[:2])
    if np.any(np.abs(gate) > 1):  # Serialized gate weights already include 1 / GATE_RANGE.
        raise ValueError("generated gate outside the scaled SiLU interval")
    activation = replay(SimpleNamespace(records=silu), control._pack(gate))[-1]
    activated_rows = activation.reshape(control.WIDTH, control.STRIDE)[:, :control.ROWS].T
    mlp = source + control._pack((activated_rows * up) @ matrices[2].T)
    return np.stack((rms, mlp))


def _pin(data, digest, label):
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"composed gain {label} digest drift")


def _check_rms_quote(prefix_peaks, quote, original_retained, count):
    if (prefix_peaks != (57, 77) or quote["operations"] != count or quote["live_towers"] != 193
            or count > control.PLAN_LIMIT or quote["live_towers"] > control.LIVE_CAP
            or original_retained != 213
            or quote["input_towers"] != TOWER_PATH[:1] or quote["output_towers"] != TOWER_PATH[1]
            or quote["logical_rotations"] != list(control.ROTATIONS)):
        raise ValueError("composed gain operation or last-use quote drift")


def _pinned_fixture(data, legacy, schedule):
    _pin(data, FIXTURE_SHA256, "fixture")
    _pin(legacy, ARMS["baseline"][3], "legacy full plan")
    if schedule["tower_path"] != TOWER_PATH or schedule["rms_live_tower_limit"] != 195:
        raise ValueError("legacy post-MLP tower path or cap drift")
    source = np.frombuffer(data, dtype="<f8").reshape(2, control.SLOTS)
    original = []
    offset = 0
    for operand, digest in zip(source, OPERANDS, strict=True):
        if blake2b(operand, digest_size=32).hexdigest() != digest:
            raise ValueError("composed gain phase operand drift")
        records, offset = _records(legacy, offset, 114)
        original.append(records)
    suffix = legacy[offset:]
    _pin(suffix, SUFFIX_SHA256, "SiLU/MLP suffix")
    return source, original, suffix


def _comparison(data, legacy, expected, schedule):
    source, original, suffix = _pinned_fixture(data, legacy, schedule)
    silu, offset = _records(suffix, 0, 26)
    matrices = _projection_matrices(suffix[offset:])
    held = control.RMS_TOWERS + control.TERMINAL_TOWERS
    results = {}
    plans = {}
    for arm, (insert, prefix_digest, rms_digest, plan_digest) in ARMS.items():
        parts, phases, outputs = [], [], []
        count = 114 if insert is None else 118
        gain = 1 if insert is None else 16
        for operand, records in zip(source, original, strict=True):
            encoded, prefix, prefix_peaks, quote, original_retained = _build(records, insert, gain)
            _pin(encoded, rms_digest, f"{arm} RMS")
            if blake2b(prefix, digest_size=32).hexdigest() != prefix_digest:
                raise ValueError("composed gain prefix graph drift")
            _check_rms_quote(prefix_peaks, quote, original_retained, count)
            parts.append(encoded)
            decoded, _ = _records(encoded, 0, count)
            outputs.append(_clear_outputs(operand, decoded, silu, matrices, gain))
            phases.append(dict(quote, original_retained_skip_live_towers=original_retained))
        full_plan = b"".join(parts) + suffix
        _pin(full_plan, plan_digest, f"{arm} full plan")
        outputs = np.asarray(outputs)
        padding = outputs.reshape(2, 2, control.WIDTH, control.STRIDE)[..., control.ROWS:]
        if np.any(padding):
            raise ValueError("composed gain changed terminal padding")
        results[arm] = {
            "full_plan_sha256": plan_digest, "rms_plan_sha256": rms_digest,
            "prefix_blake2b256": prefix_digest, "reduction_gain": gain,
            "prefix_operations": unpack_from("<H", prefix)[0],
            "prefix_live_towers_trimmed": prefix_peaks[0],
            "prefix_live_towers_with_original_skip": prefix_peaks[1],
            "rms_schedules": phases,
            "peak_live_towers_with_held_reply": max(phase["live_towers"] for phase in phases) + held,
            "rms_max_abs_error_per_phase": np.max(np.abs(outputs[:, 0] - expected[:, 0]), axis=1).tolist(),
            "mlp_padding_max_abs": 0.0,
            **control.verify(outputs.astype("<f8").tobytes(), expected),
        }
        plans[arm] = full_plan
    return plans, {
        "scope": "generated CPU clear replay; RMS and SiLU rounded at 42 bits, no CKKS noise or native admission",
        "fixture_sha256": FIXTURE_SHA256, "operand_blake2b256": OPERANDS, "silu_mlp_suffix_sha256": SUFFIX_SHA256,
        "tower_path": TOWER_PATH, "rotation_keys": control.ROTATIONS, "relinearization_keys": 1,
        "rms_live_tower_cap": 195, "held_reply_live_tower_cap": 195 + held, "arms": results,
    }


def comparison():
    """Return generated plan bytes by arm and their independently replayed clear report."""
    return _comparison(*control.fixture())


def _mixed_rows():
    profile = control.TRAINED_POST_RMS
    low, _ = control.REPEATED_CONTROL
    targets = (low * (1 + 16 * np.finfo(np.float64).eps), low + 2**-20)
    features = np.arange(control.WIDTH)
    pairs = []
    for index, target in enumerate(targets):
        amplitude = np.sqrt(target / profile.gain**2 - profile.epsilon)
        signs = np.where((features >> (index + 2)) & 1, -1, 1)
        dense = amplitude * signs
        sparse = np.where(features % 4 == index, 2 * amplitude * signs, 0.0)
        pairs.append((dense, sparse))
    dense, sparse = pairs[0]
    # Decode phases are independent operands; neither inherits a prefill lane.
    return np.array([*pairs[0], *pairs[1]]), sparse[None, :], dense[None, :]


def _packed_mlp_delta(rms, silu, tables, active_rows, *, observe_rotation=None, observe_stage=None):
    """Replay serialized BSGS diagonals before the unmasked residual add."""
    arithmetic = RoundedArithmetic(42)

    def rotate(value, step):
        rotated = np.roll(value, -step)
        if observe_rotation is not None:
            observe_rotation(value, step, rotated)
        return rotated

    dense = SimpleNamespace(
        encoder=SimpleNamespace(slot_count=lambda: control.SLOTS),
        rotate=rotate,
        multiply_plain=lambda value, coefficients: value * arithmetic.encode(coefficients),
        add=np.add,
    )
    gate, up = map(arithmetic.encode, _dense_tiles(dense, rms, tables[:2], active_rows, control.STRIDE, BABIES))
    if not np.isfinite(gate).all() or np.any(np.abs(gate) > 1):
        raise ValueError("generated packed gate outside the scaled SiLU interval")
    if np.any(np.stack((gate, up)).reshape(2, control.WIDTH, control.STRIDE)[..., active_rows:]):
        raise ValueError("nonzero mixed generated projection padding")
    activation = replay(SimpleNamespace(records=silu), gate)[-1]
    gated = arithmetic.multiply(activation, up)
    delta, = _dense_tiles(dense, gated, tables[2:], active_rows, control.STRIDE, BABIES)
    if observe_stage is not None:
        observe_stage(up, activation, gated)
    return arithmetic.encode(delta), gate * control.GATE_RANGE


def _packed_mlp_replay(source, rms, silu, tables, active_rows):
    delta, gate = _packed_mlp_delta(rms, silu, tables, active_rows)
    arithmetic = RoundedArithmetic(42)
    return arithmetic.add(arithmetic.encode(source), delta), gate


def _mixed_terminal_report(actual, expected, phase, *, mode):
    if type(phase) is not _MixedPhase or type(mode) is not _MixedMode:
        raise ValueError("invalid mixed generated terminal binding")
    return _terminal_metrics(actual, expected, phase.value[2], encrypted=mode is _MixedMode.ENCRYPTED,
                             binding=(mode, phase))


def _terminal_metrics(actual, expected, active_rows, *, encrypted=False, binding=None):
    """Mixed arms refuse on first failure; fixed encrypted diagnostics report finite misses."""
    def refuse(criterion, message):
        if binding is not None:
            raise _MixedTerminalRefused(*binding, criterion)
        raise ValueError(message)

    if actual.shape != (2, control.SLOTS) or expected.shape != actual.shape:
        refuse(_MixedCriterion.SHAPE, "invalid mixed generated terminal shape")
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        refuse(_MixedCriterion.NONFINITE, "nonfinite mixed generated terminal")
    actual, expected = (value.reshape(2, control.WIDTH, control.STRIDE) for value in (actual, expected))
    if np.any(expected[..., active_rows:]):
        refuse(_MixedCriterion.REFERENCE_PADDING, "nonzero mixed generated terminal padding")
    if not encrypted and np.any(actual[..., active_rows:]):
        refuse(_MixedCriterion.CLEAR_PADDING, "nonzero mixed generated terminal padding")
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        error = np.subtract(actual, expected)
        np.abs(error, out=error)
        reference_norm = np.linalg.norm(expected[0, :, :active_rows], axis=0)
        relative = np.linalg.norm(error[0, :, :active_rows], axis=0) / reference_norm
    padding = error[..., active_rows:].max(axis=(1, 2))
    mlp_error = float(error[1].max())
    rms_pass = bool(np.isfinite(reference_norm).all() and np.isfinite(relative).all()
                    and np.all(relative <= control.RELATIVE_TARGET))
    padding_pass = bool(np.all(padding <= control.RELATIVE_TARGET))
    mlp_pass = mlp_error <= control.CONTEXT_CKKS_ATOL
    if binding is not None or not encrypted:
        if not rms_pass:
            refuse(_MixedCriterion.RMS_ROW_RELATIVE, "mixed generated RMS exceeds output bounds")
        if padding[0] > control.RELATIVE_TARGET:
            refuse(_MixedCriterion.RMS_PADDING, "mixed generated RMS exceeds output bounds")
        if padding[1] > control.RELATIVE_TARGET:
            refuse(_MixedCriterion.MLP_PADDING, "mixed generated MLP exceeds output bound")
        if not mlp_pass:
            refuse(_MixedCriterion.MLP_ALL, "mixed generated MLP exceeds output bound")
    active = error[..., :active_rows].max(axis=(1, 2))
    result = {
        "checked_terminal_slots": actual.size,
        "rms_relative_l2_per_row": [float(x) if np.isfinite(x) else None for x in relative],
        "max_abs_error_active_by_terminal": [float(x) if np.isfinite(x) else None for x in active],
        "max_abs_error_inactive_by_terminal": padding.tolist(),
        "max_abs_inactive_by_terminal": np.abs(actual[..., active_rows:]).max(axis=(1, 2)).tolist(),
        "mlp_max_abs_error_all_slots": mlp_error if np.isfinite(mlp_error) else None,
    }
    if encrypted and binding is None:
        result.update(rms_pass=rms_pass, padding_pass=padding_pass, mlp_pass=mlp_pass,
                      numeric_pass=rms_pass and padding_pass and mlp_pass)
    return result


def _check_mixed_energy(energies, bounds, oracle):
    for exact, (low, high), measured in zip(energies, bounds, oracle, strict=True):
        if not (Fraction(float(low)) <= exact <= Fraction(float(high)) and low <= measured <= high):
            raise ValueError("mixed generated energy outside outward bounds")


def _mixed_fixture(gain=16):
    """Build the pinned 4/1/1 operands, plan, and independent terminal oracle."""
    plan_digest = _MIXED_PLAN_PINS[gain]
    rms_records = 114 + _gain_steps(gain)
    gamma, weights = control._generated_gamma(), control._generated_weights()
    coeff, _ = control.chebyshev_seed(control.REPEATED_CONTROL)
    suffix, suffix_schedule = control._mlp_suffix(weights)
    _pin(suffix, SUFFIX_SHA256, "SiLU/MLP suffix")
    silu, offset = _records(suffix, 0, 26)
    tables = np.frombuffer(suffix, dtype="<f8", offset=offset).reshape(3, control.WIDTH, control.WIDTH)
    inputs, parts, phases, phase_energies, terminals = [], [], [], [], []
    for phase, rows in zip(_MixedPhase, _mixed_rows(), strict=True):
        _, prefix, active_rows = phase.value
        bounds = control._row_preflight(rows, active_rows=active_rows)
        if np.any(np.abs(rows) > 1 / 16):
            raise ValueError("mixed generated residual exceeds the 1/16 ceiling")
        source = control._pack(rows)
        inputs.append(source)
        expected, oracle_energy = control._oracle(rows, gamma, weights, active_rows=active_rows)
        terminals.append(expected)
        plan, _, _ = control.replacement_plan(
            lambda a, t, _: control.blocked_chebyshev(a, t, coeff),
            control.REPEATED_CONTROL, 0, control.ENTRY_TOWERS, gamma, active_rows,
        )
        encoded, reduction_prefix, prefix_peaks, quote, retained = _build(plan.records, SQUARE_RECORD, gain)
        if gain == 64:
            prefix_digest, prefill_rms_digest, _ = HIGHER_GAIN_PINS[gain]
            _pin(reduction_prefix, prefix_digest, "mixed reduction prefix")
            _pin(encoded, prefill_rms_digest if active_rows == control.ROWS else _MIXED_PRE64_DECODE_SHA256,
                 "mixed phase RMS")
        _check_rms_quote(prefix_peaks, quote, retained, rms_records)
        parts.append(encoded)
        records, _ = _records(encoded, 0, rms_records)
        values, energies, affine_error = _replay_rms(source, records, gain, active_rows)
        rms = values[-1]
        _check_mixed_energy(energies, bounds, oracle_energy)
        phase_energies.append(energies)
        mlp, gate = _packed_mlp_replay(source, rms, silu, tables, active_rows)
        gate = gate.reshape(control.WIDTH, control.STRIDE)[:, :active_rows].T
        oracle_gate = expected[0].reshape(control.WIDTH, control.STRIDE)[:, :active_rows].T @ weights[0].T
        phases.append({
            "prefix_length": prefix, "active_rows": active_rows,
            "nonzero_features_per_row": np.count_nonzero(rows, axis=1).tolist(),
            "scaled_energy_exact_per_row": [str(energy) for energy in energies],
            "scaled_energy_outward_bounds_per_row": bounds.tolist(),
            "scaled_energy_oracle_per_row": oracle_energy.tolist(),
            "affine_max_abs_error_per_row": affine_error.tolist(),
            "packed_gate_max_abs_per_row": np.abs(gate).max(axis=1).tolist(),
            "oracle_gate_max_abs_per_row": np.abs(oracle_gate).max(axis=1).tolist(),
            "gate_max_abs_error_per_row": np.abs(gate - oracle_gate).max(axis=1).tolist(),
            "residual_max_abs": float(np.abs(rows).max()),
            "reduction_prefix_operations": unpack_from("<H", reduction_prefix)[0],
            "rms_schedule": dict(quote, original_retained_skip_live_towers=retained),
            **_mixed_terminal_report(np.stack((rms, mlp)), expected, phase, mode=_MixedMode.CLEAR),
        })

    (near_dense, near_sparse, offset_dense, offset_sparse), (decode_sparse,), (decode_dense,) = phase_energies
    if not near_dense == near_sparse == decode_sparse == decode_dense or offset_dense != offset_sparse:
        raise ValueError("mixed generated paired energies differ")
    data = np.asarray(inputs, dtype="<f8").tobytes()
    plan = b"".join(parts) + suffix
    _pin(data, MIXED_FIXTURE_SHA256, "mixed fixture")
    _pin(plan, plan_digest, "mixed full plan")
    held_pair = control.RMS_TOWERS + control.TERMINAL_TOWERS
    held = held_pair * (len(phases) - 1)
    peak = max(phase["rms_schedule"]["live_towers"] for phase in phases) + held
    cap = control.LIVE_CAP + held_pair
    report = {
        "scope": "generated 4/1/1 CPU clear replay at 42 bits; no CKKS noise or native admission",
        "fixture_sha256": MIXED_FIXTURE_SHA256, "full_plan_sha256": plan_digest,
        "silu_mlp_suffix_sha256": SUFFIX_SHA256,
        "reduction_gain": gain, "inverse_rms_degree": len(coeff) - 1, "tower_path": TOWER_PATH,
        "rotation_keys": control.ROTATIONS, "relinearization_keys": 1,
        "rms_target": control.RELATIVE_TARGET, "mlp_target": control.CONTEXT_CKKS_ATOL,
        "rms_live_tower_cap": control.LIVE_CAP, "held_reply_live_tower_cap": cap,
        "held_reply_live_towers": held, "peak_live_towers_with_held_replies": peak,
        "held_reply_live_tower_excess": max(0, peak - cap),
        "checked_terminal_slots": sum(phase["checked_terminal_slots"] for phase in phases),
        "phases": phases,
    }
    return data, plan, np.asarray(terminals), suffix_schedule, report


def mixed_comparison(gain=16):
    """Replay the generated 4/1/1 case; report CPU evidence only."""
    return _mixed_fixture(gain)[-1]


def _terminal_report(output, expected):
    actual = np.frombuffer(output, dtype="<f8").reshape(expected.shape)
    metrics = control.terminal_metrics(actual, expected)
    difference = np.abs(actual - expected).reshape(2, 2, control.WIDTH, control.STRIDE)
    failures = {
        "rms_relative_l2_rows": (np.asarray(metrics["rms_relative_l2_per_row"]) > control.RELATIVE_TARGET).tolist(),
        "rms_padding_phases": (np.asarray(metrics["rms_padding_abs_error_per_phase"]) > control.RELATIVE_TARGET).tolist(),
        "mlp_phases": (np.asarray(metrics["mlp_max_abs_error_per_phase"]) > control.CONTEXT_CKKS_ATOL).tolist(),
    }
    return {
        **metrics,
        "max_abs_error_active_by_phase_and_terminal": difference[..., :control.ROWS].max(axis=(2, 3)).tolist(),
        "max_abs_error_padding_by_phase_and_terminal": difference[..., control.ROWS:].max(axis=(2, 3)).tolist(),
        "threshold_failures": failures,
        "numeric_pass": not any(np.any(flags) for flags in failures.values()),
    }


def _resource_quote(data, plan, schedule, expected, *, private_reply=False):
    # Charge the original plan buffers plus the native snapshot and C++17 parser copy.
    quote = control.resource_quote(data, plan, schedule, plan_copies=4, private_reply=private_reply)
    tower_bytes = 2 * 131072 * 8
    phases = len(MIXED_PHASES) if private_reply else 2
    commit_bytes = len(b"PLLMCKKSREPLY1\0") + 8 + 32 if private_reply else 0
    return {
        **quote,
        "fixture_bytes": len(data),
        "plan_bytes": len(plan),
        "decoded_terminal_bytes": expected.nbytes,
        "ciphertext_upload_bytes": 2 * phases * (8 + control.ENTRY_TOWERS * tower_bytes),
        "ciphertext_download_bytes": phases * (16 + (control.RMS_TOWERS + control.TERMINAL_TOWERS) * tower_bytes),
        # Admission marker, arm, two hexadecimal pins, challenge; then epoch and confirmation.
        "admission_upload_bytes": 1 + 2 * 64 + 32 + 32,
        "admission_download_bytes": (1 + 1 + 2 * 64 + 32) + (1 + 64),
        **({
            "reply_commit_bytes": commit_bytes,
            "evaluation_key_wire_bytes": quote["key_spool_bytes"] + quote["key_spool_records"] * (8 + 32 + 32),
        } if private_reply else {}),
    }


def _prefix_headroom(source, records, values, gain):
    """Bound ideal coefficients using the existing checked 42-bit scale profile."""
    if not np.all(np.abs(source) <= 1 / 16):
        raise ValueError("generated higher-gain residual exceeds the 1/16 ceiling")
    doublings = _gain_steps(gain)
    reduction = AFFINE_RECORD - 1 + doublings
    coefficient = np.frombuffer(records[reduction], dtype="<f8", offset=6)
    reduced_bound = control.WIDTH * gain
    # Use the same unit-square ceiling and affine coefficient as the native
    # ideal check, conservatively including half a 42-bit quantum in the affine.
    arithmetic = RoundedArithmetic(42)
    checks = (
        ("pre_rescale_square", control.ENTRY_TOWERS, 2,
         np.square(values[SQUARE_RECORD - 1]).max(), 1),
        ("gained_reduction", control.ENTRY_TOWERS - 1, 1,
         np.abs(values[SQUARE_RECORD:reduction + 1]).max(), reduced_bound),
        ("pre_rescale_affine", control.ENTRY_TOWERS - 1, 2,
         np.abs(values[reduction] * arithmetic.encode(coefficient)).max(),
         reduced_bound * (np.abs(coefficient).max() + 2**-43)),
    )
    report = {}
    for label, towers, degree, actual, bound in checks:
        # Scales are within 1e-4 of 2**42. The checked rescale relation
        # implies each dropped prime q > 2**41; omit the two unchecked
        # base limbs. Charge a full 2**17 ring factor and one rounding bit.
        modulus_floor_bits = 41 * (towers - 2)
        margin = modulus_floor_bits - 1 - (log2(bound) + degree * 43 + 17 + 1)
        if not 0 <= actual <= bound or margin <= 0:
            raise ValueError(f"generated higher-gain {label} ideal slot headroom exhausted")
        report[label] = {
            "actual_slot_max_abs": float(actual), "conservative_slot_bound": float(bound),
            "towers": towers, "scale_degree": degree, "modulus_floor_bits": modulus_floor_bits,
            "conservative_coefficient_margin_bits": margin,
        }
    return report


def higher_gain_comparison():
    """Compare the pinned 32× and 64× pre-rotation plans on CPU only."""
    return _higher_gain_comparison(*control.fixture(), gains=HIGHER_GAIN_PINS)


def _higher_gain_comparison(data, legacy, expected, schedule, *, gains):
    source, original, suffix = _pinned_fixture(data, legacy, schedule)
    silu, offset = _records(suffix, 0, 26)
    tables = np.frombuffer(suffix, dtype="<f8", offset=offset).reshape(3, control.WIDTH, control.WIDTH)
    baseline_quote = _resource_quote(data, legacy, schedule, expected)
    plans, results = {}, {}
    for gain in gains:
        prefix_digest, rms_digest, plan_digest = HIGHER_GAIN_PINS[gain]
        doublings = _gain_steps(gain)
        count = 114 + doublings
        parts, phases, outputs, headroom = [], [], [], []
        for operand, records in zip(source, original, strict=True):
            encoded, prefix, prefix_peaks, quote, retained = _build(records, SQUARE_RECORD, gain)
            _pin(prefix, prefix_digest, f"{gain}x prefix")
            _pin(encoded, rms_digest, f"{gain}x RMS")
            _check_rms_quote(prefix_peaks, quote, retained, count)
            parts.append(encoded)
            phases.append(dict(quote, original_retained_skip_live_towers=retained))
            decoded, _ = _records(encoded, 0, count)
            values, _, _ = _replay_rms(operand, decoded, gain, control.ROWS)
            headroom.append(_prefix_headroom(operand, decoded, values, gain))
            mlp, _ = _packed_mlp_replay(operand, values[-1], silu, tables, control.ROWS)
            outputs.append(np.stack((values[-1], mlp)))
        plan = b"".join(parts) + suffix
        _pin(plan, plan_digest, f"{gain}x full plan")
        outputs = np.asarray(outputs, dtype="<f8")
        if np.any(outputs.reshape(2, 2, control.WIDTH, control.STRIDE)[..., control.ROWS:]):
            raise ValueError("higher composed gain changed terminal padding")
        metrics = _terminal_report(outputs.tobytes(), expected)
        if not metrics["numeric_pass"]:
            raise ValueError("higher composed gain clear terminal bounds exceeded")
        quote = _resource_quote(data, plan, {
            **schedule, "rms": phases,
            "rms_with_original_retained_skip": [{"live_towers": p["original_retained_skip_live_towers"]} for p in phases],
        }, expected)
        added_bytes = len(plan) - len(legacy)
        peak_delta = quote["estimated_peak_bytes"] - baseline_quote["estimated_peak_bytes"]
        # Six-byte self-adds, four plan copies, then the existing 25% margin.
        if (added_bytes != len(source) * 6 * doublings
                or peak_delta != 5 * added_bytes
                or quote["peak_evaluation_live_towers_including_held_results"] != 205):
            raise ValueError("higher composed gain byte or peak quote drift")
        results[gain] = {
            "reduction_gain": gain, "inserted_self_adds": doublings,
            "prefix_operations": unpack_from("<H", prefix)[0], "prefix_sha256": prefix_digest,
            "rms_plan_sha256": rms_digest, "full_plan_sha256": plan_digest,
            "full_plan_blake2b256": blake2b(plan, digest_size=32).hexdigest(),
            "rms_schedules": phases, "ideal_headroom_per_phase": headroom,
            "extra_plan_bytes_vs_baseline": added_bytes, "extra_estimated_peak_bytes_vs_baseline": peak_delta,
            "resource_quote": quote,
            **metrics,
        }
        plans[gain] = plan
    return plans, {
        "scope": "generated 4/4 CPU clear 42-bit packed replay and ideal coefficient bounds; no CKKS noise or native admission",
        "fixture_sha256": FIXTURE_SHA256, "operand_blake2b256": OPERANDS, "silu_mlp_suffix_sha256": SUFFIX_SHA256,
        "tower_path": TOWER_PATH, "rotation_keys": control.ROTATIONS, "relinearization_keys": 1,
        "packed_operation_limit": control.PLAN_LIMIT, "rms_live_tower_cap": control.LIVE_CAP,
        "held_reply_live_tower_cap": control.LIVE_CAP + control.RMS_TOWERS + control.TERMINAL_TOWERS,
        "rms_target": control.RELATIVE_TARGET, "mlp_target": control.CONTEXT_CKKS_ATOL,
        "estimated_peak_bytes_baseline": baseline_quote["estimated_peak_bytes"], "arms": results,
    }


def _mixed_live_fixture(gain=16):
    data, plan, expected, silu, clear = _mixed_fixture(gain)
    rms = [phase["rms_schedule"] for phase in clear["phases"]]
    schedule = {
        "phases": [{"prefix_length": prefix, "active_rows": rows} for prefix, rows in MIXED_PHASES],
        "rms": rms,
        "silu": silu,
        "rms_with_original_retained_skip": [{"live_towers": phase["original_retained_skip_live_towers"]}
                                           for phase in rms],
    }
    return data, plan, expected, schedule, clear


def _mixed_live_report(output, expected):
    shape = (len(_MixedPhase), 2, control.SLOTS)
    if len(output) != np.prod(shape) * np.dtype("<f8").itemsize:
        # A malformed whole reply is not a phase-local numerical refusal.
        raise ValueError("invalid mixed generated reply length")
    actual = np.frombuffer(output, dtype="<f8").reshape(shape)
    phases = [
        _mixed_terminal_report(value, oracle, phase, mode=_MixedMode.ENCRYPTED)
        for value, oracle, phase in zip(actual, expected, _MixedPhase, strict=True)
    ]
    return {"checked_terminal_slots": sum(phase["checked_terminal_slots"] for phase in phases),
            "numeric_pass": True, "terminal_phases": phases}


def live(probe, arm):
    if arm not in COMPOSED_GAIN_ARMS:
        raise ValueError("invalid generated composed gain arm")
    private_reply = arm in _MIXED_GAINS
    if private_reply:
        data, plan, expected, schedule, selected = _mixed_live_fixture(_MIXED_GAINS[arm])
    else:
        data, legacy, expected, schedule = control.fixture()
        if arm == "pre64":
            plans, clear = _higher_gain_comparison(data, legacy, expected, schedule, gains=(64,))
            selected = clear["arms"][64]
            plan = plans[64]
        else:
            plans, clear = _comparison(data, legacy, expected, schedule)
            selected = clear["arms"][arm]
            plan = plans[arm]
        del plans, legacy
        schedule["rms"] = selected["rms_schedules"]
        schedule["rms_with_original_retained_skip"] = [
            {"live_towers": phase["original_retained_skip_live_towers"]} for phase in schedule["rms"]
        ]
    quote = _resource_quote(data, plan, schedule, expected, private_reply=private_reply)
    refusal = None

    def measure(resources):
        nonlocal refusal
        scratch_fd = os.open(os.environ.get("TMPDIR", "/tmp"), os.O_RDONLY | os.O_DIRECTORY)
        try:
            scratch = os.fstatvfs(scratch_fd)
            if scratch.f_frsize * scratch.f_bavail < quote["minimum_scratch_disk_bytes"]:
                raise ValueError("insufficient temporary disk space for composed gain evaluation keys")
            started = perf_counter()
            output = control.run_roles(
                probe, data, packed_plan=plan, resources=resources, composed_gain_42=arm,
                rms_scratch_fd=scratch_fd, continuation_evaluator_threads=1, timeout=control.TIMEOUT,
            )
        finally:
            os.close(scratch_fd)
        if private_reply:
            try:
                terminals = _mixed_live_report(output, expected)
            except _MixedTerminalRefused as error:
                # Preserve only the allowlisted label. Complete supervision
                # before handing it off; never stage a numeric result.
                refusal = error.key
                return {}
        else:
            terminals = _terminal_report(output, expected)
        return {
            "scope": ("encrypted generated 4/1/1 RMS and MLP tail; no KV or attention continuity"
                      if private_reply else "encrypted generated composed RMS and MLP; mixed-token domain uncertified"),
            "arm": arm,
            "fixture_sha256": MIXED_FIXTURE_SHA256 if private_reply else FIXTURE_SHA256,
            "clear_comparison": selected,
            "schedule": schedule,
            "rms_target": control.RELATIVE_TARGET,
            "mlp_target": control.CONTEXT_CKKS_ATOL,
            "elapsed_seconds": perf_counter() - started,
            **terminals,
        }

    # Legacy gain comparisons retain finite numerical failures as measurements.
    # The mixed arm requires its six-tile oracle to pass before publication.
    result = control.supervise_ckks_control(
        measure, quote, stage_report=lambda report: None if refusal is not None else control._encode_report(report),
    )
    if refusal is not None:
        raise _MixedTerminalRefused(*refusal)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openfhe-probe", type=Path)
    parser.add_argument("--arm", choices=COMPOSED_GAIN_ARMS)
    clear = parser.add_mutually_exclusive_group()
    clear.add_argument("--mixed-clear", action="store_true",
                       help="run the generated 4/1/1 CPU-only comparison (default 16x; select 64x with --arm mixed-pre64)")
    clear.add_argument("--higher-gain-clear", action="store_true", help="run the 32x/64x generated 4/4 CPU-only comparison")
    args = parser.parse_args()
    if args.mixed_clear:
        if args.arm is not None and args.arm not in _MIXED_GAINS:
            parser.error("--mixed-clear requires a mixed arm")
    elif (args.openfhe_probe is None) != (args.arm is None):
        parser.error("--openfhe-probe and --arm must be supplied together")
    try:
        if args.mixed_clear or args.higher_gain_clear:
            if args.openfhe_probe is not None:
                parser.error(f"{'--mixed-clear' if args.mixed_clear else '--higher-gain-clear'} is CPU-only")
            report = mixed_comparison(_MIXED_GAINS.get(args.arm, 16)) if args.mixed_clear else higher_gain_comparison()[1]
            print(json.dumps(report, indent=2, allow_nan=False))
        elif args.openfhe_probe is None:
            print(json.dumps(comparison()[1], indent=2, allow_nan=False))
        else:
            print(live(args.openfhe_probe.resolve(strict=True), args.arm), end="")
    except _MixedTerminalRefused as error:
        raise SystemExit(_MIXED_REFUSAL_LINES[error.key]) from None


if __name__ == "__main__":
    main()
