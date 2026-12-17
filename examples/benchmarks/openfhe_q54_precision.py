"""Local generated Q54 projection and post-RMS precision screen, 4+1+1 rows."""

from struct import pack, unpack_from

import numpy as np

from examples.benchmarks import openfhe_fixed_tail as tail
from examples.benchmarks.openfhe_q54_checks import checks as baseline
from pllm.metrics import BenchmarkCheck, BenchmarkChecks
from pllm.runtime.ckks_diagonal_chain import dense_projection_diagonals


control = tail.control
PHASE_ROWS = tuple(rows for _, rows in tail.packed.MIXED_PHASES)
ROWS = sum(PHASE_ROWS)


def _operands():
    rng = np.random.default_rng(54)
    width = control.WIDTH
    source = rng.normal(0, 0.02, (ROWS, width))
    weights = rng.normal(0, 0.04, (width, width))
    gamma = rng.uniform(0.5, 1.5, width)
    # Exercise both ends of the prefill range again in one-row decode tiles.
    directions = rng.normal(size=source.shape)
    residual = directions / np.linalg.norm(directions, axis=1)[:, None]
    residual *= np.array([0.07, 0.11, 0.17, 0.26, 0.07, 0.26])[:, None]
    skip = 4 * residual - source @ weights.T
    control._row_preflight(residual, active_rows=ROWS)
    return source, weights, skip, gamma


def _compose(records):
    """Replace 64 and 512 by two half-rotations; remap both SSA operands."""
    steps, mapped = [], [0]
    for record in records:
        op, left, right = unpack_from("<HHH", record)
        left = mapped[left]
        if op in (0, 1):
            right = mapped[right]
        if op == 5 and right in (64, 512):
            right //= 2
            steps.append(pack("<HHH", op, left, right))
            left = len(steps)
        steps.append(pack("<HHH", op, left, right) + record[6:])
        mapped.append(len(steps))
    return steps


def _prepare(needed):
    source, weights, skip, gamma = _operands()
    seed, _ = control.chebyshev_seed(control.REPEATED_CONTROL)
    diagonals = dense_projection_diagonals(weights).astype("<f8").tobytes()
    phases = []
    start = 0
    for rows in PHASE_ROWS:
        wire, _ = tail._rms_plan(gamma, rows, seed, continuation=True)
        records, _ = tail.packed._records(wire, 0, tail.CONTINUATION_RMS_RECORDS)
        phase = slice(start, start + rows)
        heads = np.split(source[phase], 2, axis=1)
        # Each 64-feature head repeats across its 128-feature output tile.
        tiles = [np.tile(head, (1, 2)) for head in heads] + [skip[phase]]
        operands = b"".join(control._pack(tile).astype("<f8").tobytes() for tile in tiles)
        phases.append((tail._q54_fourfold_rms(records), operands))
        start += rows
    for name in sorted(needed):
        parts = [diagonals]
        for direct, operands in phases:
            steps = direct if name == "direct.bin" else _compose(direct)
            parts.extend((pack("<H", len(steps)), b"".join(steps), operands))
        yield name, b"".join(parts)


def _measurements(payload):
    if len(payload) != len(PHASE_ROWS) * 16 * control.SLOTS + 1 or not payload.endswith(b"\n"):
        raise ValueError("wrong precision output length")
    slots = np.frombuffer(payload[:-1], dtype="<f8").reshape(len(PHASE_ROWS), 2, control.WIDTH, control.STRIDE)
    if not np.isfinite(slots).all():
        raise ValueError("nonfinite precision output")
    active, padding = [], []
    for phase, rows in zip(slots, PHASE_ROWS, strict=True):
        active.append(phase[:, :, :rows])
        padding.append(float(np.abs(phase[1, :, rows:]).max()))
    residual, rms = np.concatenate(active, axis=2).transpose(0, 2, 1)
    source, weights, skip, gamma = _operands()
    ideal = (skip + source @ weights.T) / 4
    expected, _ = control._rms_oracle(ideal, gamma)
    replay, _ = control._rms_oracle(residual / 4, gamma)
    norm = np.linalg.norm(expected, axis=1)

    def relative(error):
        return (np.linalg.norm(error, axis=1) / norm).tolist()

    errors = relative(rms - expected)
    return {
        "residual_l2": np.linalg.norm(residual / 4 - ideal, axis=1).tolist(),
        "replay_vs_ideal_relative_l2": relative(replay - expected),
        "decoded_vs_replay_relative_l2": relative(rms - replay),
        "rms_relative_l2": errors,
        "rms_max_abs_inactive_by_phase": padding,
        "rms_screen_pass": max(errors + padding) <= control.RELATIVE_TARGET,
    }


checks = BenchmarkChecks(
    checks=tuple(BenchmarkCheck(name, "q54-precision", (fixture,), _measurements) for name, fixture in (
        ("direct42", "direct.bin"), ("composed42", "composed.bin"), ("composed48", "composed.bin"),
    )),
    resource_policy=baseline.resource_policy,
    minimum_scratch_disk_bytes=baseline.minimum_scratch_disk_bytes,
    prepare=_prepare,
)
