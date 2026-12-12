"""Composed gain comparison on the fixed generated post-MLP fixture."""

import argparse
import json
import os
from fractions import Fraction
from hashlib import blake2b, sha256
from pathlib import Path
from struct import unpack_from
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from examples.benchmarks import openfhe_post_mlp_42 as control
from examples.benchmarks.openfhe_ckks_continuation import _schedule_quote
from examples.benchmarks.openfhe_packed_schedule import PackedSchedule
from examples.benchmarks.openfhe_post_rms_gamma_order import replay


FIXTURE_SHA256 = "5ec6dd9bd87ae48eb12b79437d0fa5814f30957e78be5de7fd7f6d9a0da5705f"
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
AFFINE_RECORD = 22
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


def _build(records, insert_after):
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
            result = schedule.add_plain(value, unpack_from("<d", record, 6)[0])
        elif op == 3:
            coefficient = np.frombuffer(record, dtype="<f8", offset=6)
            if index == AFFINE_RECORD and insert_after is not None:
                coefficient = coefficient / 16
            result = schedule.multiply_plain(value, coefficient)
        elif op == 4:
            result = schedule.negate(value)
        elif op == 5:
            result = schedule.rotate(value, rhs)
        elif op == 6:
            result = schedule.add_plain(value, np.frombuffer(record, dtype="<f8", offset=6))
        else:
            raise ValueError("unexpected composed gain opcode")
        if index == insert_after:
            for _ in range(4):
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


def _domain(source, records, gain):
    low, high = map(Fraction, control.REPEATED_CONTROL)
    profile = control.TRAINED_POST_RMS
    epsilon = Fraction(profile.epsilon) * profile.gain**2
    coefficient = 2 / ((high - low) * control.WIDTH)
    offset = (2 * epsilon - high - low) / (high - low)
    affine, shift = 21 + (4 if gain == 16 else 0), 22 + (4 if gain == 16 else 0)
    active = np.tile(np.arange(control.STRIDE) < control.ROWS, control.WIDTH)
    for index, opcode, scalar in ((affine, 3, coefficient / gain), (shift, 6, offset)):
        record = records[index]
        if (unpack_from("<HHH", record) != (opcode, index, 0)
                or not np.array_equal(np.frombuffer(record, dtype="<f8", offset=6), active * float(scalar))):
            raise ValueError("composed gain affine coefficient or epsilon offset drift")
    rows = source.reshape(control.WIDTH, control.STRIDE).T
    if np.any(rows[control.ROWS:]):
        raise ValueError("nonzero generated residual padding")
    coordinates = []
    for row in rows[:control.ROWS]:
        total = sum(Fraction(float(value))**2 for value in row) * profile.gain**2
        energy = total / control.WIDTH + epsilon
        coordinate = (gain * total) * (coefficient / gain) + offset
        if not low <= energy <= high or coordinate != (2 * energy - high - low) / (high - low):
            raise ValueError("generated energy or conjugated coordinate outside fixed domain")
        coordinates.append(float(coordinate))
    return shift + 1, np.asarray(coordinates)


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


def _clear_outputs(source, records, silu, matrices, gain):
    affine_output, coordinates = _domain(source, records, gain)
    values = replay(SimpleNamespace(records=records), source)
    affine = values[affine_output].reshape(control.WIDTH, control.STRIDE)
    if np.max(np.abs(affine[:, :control.ROWS] - coordinates)) > 2**-30 or np.any(affine[:, control.ROWS:]):
        raise ValueError("rounded affine replay differs from the exact domain coordinate")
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


def _comparison(data, legacy, expected, schedule):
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
            encoded, prefix, prefix_peaks, quote, original_retained = _build(records, insert)
            _pin(encoded, rms_digest, f"{arm} RMS")
            if blake2b(prefix, digest_size=32).hexdigest() != prefix_digest:
                raise ValueError("composed gain prefix graph drift")
            if (prefix_peaks != (57, 77) or quote["operations"] != count or quote["live_towers"] != 193
                    or original_retained != 213
                    or quote["input_towers"] != TOWER_PATH[:1] or quote["output_towers"] != TOWER_PATH[1]
                    or quote["logical_rotations"] != list(control.ROTATIONS)):
                raise ValueError("composed gain operation or last-use quote drift")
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


def _resource_quote(data, plan, schedule, expected):
    # Charge the original plan buffers plus the native snapshot and C++17 parser copy.
    quote = control.resource_quote(data, plan, schedule, plan_copies=4)
    tower_bytes = 2 * 131072 * 8
    return {
        **quote,
        "fixture_bytes": len(data),
        "plan_bytes": len(plan),
        "decoded_terminal_bytes": expected.nbytes,
        "ciphertext_upload_bytes": 4 * (8 + control.ENTRY_TOWERS * tower_bytes),
        "ciphertext_download_bytes": 2 * (16 + (control.RMS_TOWERS + control.TERMINAL_TOWERS) * tower_bytes),
        # Admission marker, arm, two hexadecimal pins, challenge; then epoch and confirmation.
        "admission_upload_bytes": 1 + 2 * 64 + 32 + 32,
        "admission_download_bytes": (1 + 1 + 2 * 64 + 32) + (1 + 64),
    }


def live(probe, arm):
    if arm not in ARMS:
        raise ValueError("invalid generated composed gain arm")
    data, legacy, expected, schedule = control.fixture()
    plans, clear = _comparison(data, legacy, expected, schedule)
    plan = plans[arm]
    del plans, legacy
    selected = clear["arms"][arm]
    schedule["rms"] = selected["rms_schedules"]
    schedule["rms_with_original_retained_skip"] = [
        {"live_towers": phase["original_retained_skip_live_towers"]} for phase in schedule["rms"]
    ]
    quote = _resource_quote(data, plan, schedule, expected)

    def measure(resources):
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
        return {
            "scope": "encrypted generated composed RMS and MLP; mixed-token domain uncertified",
            "arm": arm,
            "fixture_sha256": FIXTURE_SHA256,
            "clear_comparison": selected,
            "schedule": schedule,
            "rms_target": control.RELATIVE_TARGET,
            "mlp_target": control.CONTEXT_CKKS_ATOL,
            "elapsed_seconds": perf_counter() - started,
            **_terminal_report(output, expected),
        }

    # A finite numerical failure is a measurement. Failed role, resource, or
    # retirement gates still prevent publication.
    return control.supervise_ckks_control(measure, quote, stage_report=control._encode_report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openfhe-probe", type=Path)
    parser.add_argument("--arm", choices=ARMS)
    args = parser.parse_args()
    if (args.openfhe_probe is None) != (args.arm is None):
        parser.error("--openfhe-probe and --arm must be supplied together")
    if args.openfhe_probe is None:
        print(json.dumps(comparison()[1], indent=2, allow_nan=False))
    else:
        print(live(args.openfhe_probe.resolve(strict=True), args.arm), end="")


if __name__ == "__main__":
    main()
