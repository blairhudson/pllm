"""CPU-only numeric gate for the pinned six-row CKKS residual tail."""

from dataclasses import dataclass
from fractions import Fraction
from struct import pack, unpack_from
from types import SimpleNamespace

import numpy as np

from examples.benchmarks import openfhe_post_mlp_42 as control
from examples.benchmarks import openfhe_post_mlp_gain as packed
from examples.benchmarks.openfhe_post_rms_batch import _dot, _down, _up
from examples.benchmarks.openfhe_post_rms_certificate import _outward_float, _sqrt_bounds
from examples.benchmarks.openfhe_refresh_roles import refresh_memory_quote
from examples.benchmarks.qwen_ckks_backend_residual import CHECKPOINT_TOKENS


ENERGY_RANGE = tuple(map(Fraction, control.REPEATED_CONTROL))
# Enclose the mathematical decimal epsilon and the exact binary64 epsilon
# used by the packed replay, both scaled by the square of the RMS input gain.
ENERGY_FLOORS = tuple(sorted((
    Fraction("0.000256"),
    Fraction(control.TRAINED_POST_RMS.epsilon) * control.TRAINED_POST_RMS.gain**2,
)))
UPSTREAM_L2 = Fraction("0.001")
RESIDUAL_LIMIT = Fraction(1, 16)
SCALE_BITS = 42
REDUCTION_GAIN = 64
RMS_RECORDS = 120
CONTINUATION_RMS_RECORDS = 123
SILU_RECORDS = 26


@dataclass(frozen=True)
class FixedTailPhase:
    prefix: int
    rows: int
    residual: np.ndarray
    ideal_lower: np.ndarray
    ideal_upper: np.ndarray


@dataclass(frozen=True)
class _ContinuationTailPlan:
    rms: tuple[tuple[bytes, dict], ...]
    suffix: bytes
    silu_schedule: dict

    def wire(self):
        return b"".join([*(encoded for encoded, _ in self.rms), self.suffix])


def _packed_rows(value, rows):
    value = np.array(value, copy=True)
    if value.dtype != np.float64 or value.shape != (control.SLOTS,) or not np.isfinite(value).all():
        raise ValueError("invalid fixed-tail residual slots")
    columns = value.reshape(control.WIDTH, control.STRIDE).T
    if np.any(columns[rows:]):
        raise ValueError("nonzero fixed-tail residual padding")
    return columns[:rows]


def _energy_bounds(squared_norms):
    return tuple(2 * norm + floor for norm, floor in zip(squared_norms, ENERGY_FLOORS, strict=True))


def _row_domain(lower, upper):
    """Enclose the ideal row and the attainable extrema of its L2 ball."""
    nearest = np.maximum(0, np.maximum(lower, -upper))
    farthest = np.maximum(np.abs(lower), np.abs(upper))
    squared = tuple(sum(Fraction(float(x))**2 for x in row) for row in (nearest, farthest))
    ideal = _energy_bounds(squared)
    norms = _sqrt_bounds(squared[0])[0], _sqrt_bounds(squared[1])[1]
    minimum = _energy_bounds(max(0, norm - UPSTREAM_L2)**2 for norm in norms)
    maximum = _energy_bounds((norm + UPSTREAM_L2)**2 for norm in norms)
    min_abs, max_abs = (Fraction(float(row.max())) for row in (nearest, farthest))
    low, high = ENERGY_RANGE
    if ideal[1] < low or ideal[0] > high or min_abs > RESIDUAL_LIMIT:
        status = "ideal-counterexample"
    elif minimum[1] < low or maximum[0] > high or min_abs + UPSTREAM_L2 > RESIDUAL_LIMIT:
        status = "uniform-ball-counterexample"
    elif minimum[0] >= low and maximum[1] <= high and max_abs + UPSTREAM_L2 <= RESIDUAL_LIMIT:
        status = "fixed-token-pass"
    else:
        status = "uncertainty-overlap"
    return {
        "status": status,
        "ideal_energy": (_outward_float(ideal[0], -1), _outward_float(ideal[1], 1)),
        "energy_with_error": (_outward_float(minimum[0], -1), _outward_float(maximum[1], 1)),
        "max_abs_with_error": _outward_float(max_abs + UPSTREAM_L2, 1),
    }


def _coefficient_limit(values, limit, label):
    if not np.isfinite(values).all() or np.any(np.abs(values) > limit):
        raise ValueError(f"fixed-tail {label} coefficient outside profile")


def _real_coefficients(value):
    values = np.array(value, copy=True)
    if values.dtype.kind not in "iuf":
        raise ValueError("fixed-tail coefficients require a real numeric dtype")
    return values.astype(np.float64, copy=False)


def _packed_coefficients(records, limit, label):
    for record in records:
        opcode, = unpack_from("<H", record)
        if opcode in (2, 3, 6):
            _coefficient_limit(np.frombuffer(record, dtype="<f8", offset=6), limit, label)


def _gate_ball(lower, upper, domains, gamma, gate_weight):
    # Divide the perturbed component box by the outward RMS denominator.
    error = _outward_float(UPSTREAM_L2, 1)
    lo, hi = _down(lower - error), _up(upper + error)
    energy = np.array([domain["energy_with_error"] for domain in domains])
    denom_lo, denom_hi = _down(np.sqrt(energy[:, :1])), _up(np.sqrt(energy[:, 1:]))
    gain = control.TRAINED_POST_RMS.gain
    norm_lo = _down(gain * lo / np.where(lo < 0, denom_lo, denom_hi))
    norm_hi = _up(gain * hi / np.where(hi > 0, denom_lo, denom_hi))
    left, right = _down(np.where(gamma >= 0, norm_lo, norm_hi) * gamma), _up(
        np.where(gamma >= 0, norm_hi, norm_lo) * gamma,
    )
    bound = _dot(left, right, gate_weight, np.zeros(control.WIDTH))
    if not np.isfinite(bound).all() or np.any(np.abs(bound) > control.GATE_RANGE):
        raise ValueError("fixed-tail ideal gate enclosure exceeds [-3, 3]")


def fixed_tail_clear(tokens, phases, gamma, weights):
    """Gate six supplied residual enclosures and replay their binary64 centres.

    Caller must independently bind the enclosures to the fixed source/prefix
    and prove the upstream L2 bound. This function performs no source I/O
    and publishes no executable plan, admission signal, or ciphertext.
    """
    return _fixed_tail_clear(tokens, phases, gamma, weights)


def _rms_plan(gamma, rows, coefficients, *, continuation=False):
    plan, _, _ = control.replacement_plan(
        lambda a, t, _: control.blocked_chebyshev(a, t, coefficients),
        control.REPEATED_CONTROL, 0, control.ENTRY_TOWERS, gamma, rows,
    )
    encoded, _, peaks, quote, retained = packed._build(
        plan.records, packed.SQUARE_RECORD, REDUCTION_GAIN, continuation=continuation,
    )
    count = CONTINUATION_RMS_RECORDS if continuation else RMS_RECORDS
    packed._check_rms_quote(peaks, quote, retained, count)
    return encoded, quote


def _continuation_tail_plan(gamma, weights):
    coefficients, _ = control.chebyshev_seed(control.REPEATED_CONTROL)
    rms = tuple(_rms_plan(gamma, rows, coefficients, continuation=True) for _, rows in packed.MIXED_PHASES)
    suffix, silu_schedule = control._mlp_suffix(weights)
    return _ContinuationTailPlan(rms, suffix, silu_schedule)


def _balanced_mlp_tables(tables):
    """Mirror the generated evaluator's post-pin dyadic coefficient transform."""
    scaled = [tables[0]]
    for coefficients, exponent in zip(tables[1:], (2, -2), strict=True):
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            result = np.ldexp(coefficients, exponent)
            if np.any(np.ldexp(result, -exponent) != coefficients):
                raise ValueError("inexact generated Q54 balanced MLP coefficient")
        _coefficient_limit(result, 2, "balanced MLP")
        scaled.append(result)
    return tuple(scaled)


def _q54_exact_ldexp(values, exponent, label):
    """Change units only when every finite slot survives a round trip."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        scaled = np.ldexp(values, exponent)
        if not np.isfinite(scaled).all() or np.any(np.ldexp(scaled, -exponent) != values):
            raise ValueError(f"inexact Q54 {label} scaling")
    return scaled


def _q54_fourfold(values, limit, label):
    if np.isinf(values).any():
        _coefficient_limit(values, limit, label)
    try:
        scaled = _q54_exact_ldexp(values, 2, label)
    except ValueError:
        raise ValueError(f"inexact generated Q54 {label} scaling") from None
    _coefficient_limit(scaled, limit, label)
    return scaled


def _q54_fourfold_rms(records):
    # Drop the first two doublings and bind both consumers of the original
    # 16× numerator (the square and final multiply) to the new 4× value.
    headers = [unpack_from("<HHH", record) for record in records]
    if (len(records) != CONTINUATION_RMS_RECORDS
            or headers[:5] != [(0, 0, 0), (0, 1, 1), (0, 2, 2), (0, 3, 3), (1, 4, 4)]
            or headers[-2] != (1, 4, len(records) - 2)
            or headers[-1] != (3, len(records) - 1, 0)):
        raise ValueError("generated Q54 fourfold RMS schedule differs")
    result = []
    for record, (op, left, right) in zip(records[2:], headers[2:], strict=True):
        if left < 2 or (op in (0, 1) and right < 2):
            raise ValueError("unexpected early Q54 RMS consumer")
        result.append(pack("<HHH", op, left - 2, right - 2 if op in (0, 1) else right) + record[6:])
    return result


def _q54_fourfold_mlp_tables(tables):
    gate, up, down = tables
    _coefficient_limit(down, 1 / 16, "folded down")
    return gate, _q54_fourfold(up, 1 / 8, "up"), down


def _q54_fourfold_terminals(plan, residuals, *, generated_limits=True, check_work=None):
    silu, offset = packed._records(plan.suffix, 0, SILU_RECORDS)
    tables = np.frombuffer(plan.suffix, dtype="<f8", offset=offset).reshape(3, control.WIDTH, control.WIDTH)
    if generated_limits:
        tables = _q54_fourfold_mlp_tables(tables)
    else:
        _packed_coefficients(silu, 2, "SiLU")
        _coefficient_limit(tables, 2, "dense")
        gate, up, down = tables
        tables = gate, _q54_exact_ldexp(up, 2, "up"), down
    terminals = []
    for (_, rows), residual, (wire, _) in zip(packed.MIXED_PHASES, residuals, plan.rms, strict=True):
        if check_work is not None:
            check_work()
        records, _ = packed._records(wire, 0, CONTINUATION_RMS_RECORDS)
        carried = _q54_exact_ldexp(residual, 2, "residual")
        values = packed.replay(SimpleNamespace(records=_q54_fourfold_rms(records)), carried)
        if not generated_limits:
            # Validate the serialized pre64 affine coefficient and semantic
            # energy, then check the same coordinate in the shortened program.
            source_rows = _packed_rows(residual, rows)
            affine_output, coordinates, energies = packed._domain(residual, records, REDUCTION_GAIN,
                                                                 active_rows=rows)
            _, oracle_energy = control._rms_oracle(source_rows, np.ones(control.WIDTH))
            packed._check_mixed_energy(energies, control._row_preflight(source_rows, active_rows=rows),
                                       oracle_energy)
            affine = values[affine_output - 2].reshape(control.WIDTH, control.STRIDE)
            if (not np.isfinite(affine).all() or np.any(affine[:, rows:])
                    or np.any(np.abs(affine[:, :rows] - coordinates) > 2**-30)):
                raise ValueError("rounded affine replay differs from the exact domain coordinate")
        rms = values[-1]
        del values
        mlp, _ = packed._packed_mlp_replay(carried, rms, silu, tables, rows)
        terminals.append(np.stack((rms, _q54_exact_ldexp(mlp, -2, "MLP"))))
    return tuple(terminals)


def _fixed_tail_clear(tokens, phases, gamma, weights, *, replay_residuals=None, continuation_plan=None,
                      collect_terminal=None, balanced_mlp=False):
    # The generated composition may supply replayed slots after proving their
    # row L2 bound to the ideal boxes. The dense reference stays on ideal rows.
    tokens, phases = tuple(tokens), tuple(phases)
    if (any(type(token) is not int for token in tokens) or tokens != CHECKPOINT_TOKENS
            or any(type(phase.prefix) is not int or type(phase.rows) is not int for phase in phases)
            or tuple((phase.prefix, phase.rows) for phase in phases) != packed.MIXED_PHASES):
        raise ValueError("fixed-tail token or phase binding differs")
    gamma, weights = map(_real_coefficients, (gamma, weights))
    if gamma.shape != (control.WIDTH,) or weights.shape != (3, control.WIDTH, control.WIDTH):
        raise ValueError("fixed-tail coefficient shape differs")
    _coefficient_limit(gamma, 5, "RMS")
    # Folded gate/3, up and 2*down are the actual wire coefficients.
    _coefficient_limit(weights * np.array([1 / control.GATE_RANGE, 1, 2])[:, None, None], 2, "dense")
    residuals = (None,) * len(phases) if replay_residuals is None else replay_residuals
    reports, operands = [], []
    for phase, residual in zip(phases, residuals, strict=True):
        rows = _packed_rows(phase.residual, phase.rows)
        lower = _packed_rows(phase.ideal_lower, phase.rows)
        upper = _packed_rows(phase.ideal_upper, phase.rows)
        if np.any(lower > rows) or np.any(rows > upper):
            raise ValueError("fixed-tail centre outside ideal enclosure")
        domains = [_row_domain(lo, hi) for lo, hi in zip(lower, upper, strict=True)]
        reports.append({"prefix": phase.prefix, "rows": phase.rows, "domains": domains})
        operands.append((rows, lower, upper, residual))
    statuses = {domain["status"] for report in reports for domain in report["domains"]}
    profile = {
        "scale_bits": SCALE_BITS, "tower_path": tuple(packed.TOWER_PATH), "reduction_gain": REDUCTION_GAIN,
        "upstream_l2_radius": str(UPSTREAM_L2),
    }
    for refusal in ("ideal-counterexample", "uniform-ball-counterexample", "uncertainty-overlap"):
        if refusal in statuses:
            return {"status": refusal, "phases": reports, "checked_terminal_slots": 0, "profile": profile}

    if continuation_plan is None:
        suffix, silu_schedule = control._mlp_suffix(weights)
        coeff, _ = control.chebyshev_seed(control.REPEATED_CONTROL)
        rms_plans = (None,) * len(operands)
        rms_records = RMS_RECORDS
    else:
        suffix, silu_schedule = continuation_plan.suffix, continuation_plan.silu_schedule
        rms_plans = continuation_plan.rms
        rms_records = CONTINUATION_RMS_RECORDS
    silu, offset = packed._records(suffix, 0, SILU_RECORDS)
    _packed_coefficients(silu, 2, "SiLU")
    tables = np.frombuffer(suffix, dtype="<f8", offset=offset).reshape(weights.shape)
    _coefficient_limit(tables, 2, "dense")
    if balanced_mlp:
        tables = _balanced_mlp_tables(tables)
    plan_bytes = len(suffix)
    for (rows, lower, upper, residual), report, rms_plan in zip(operands, reports, rms_plans, strict=True):
        active_rows = len(rows)
        source = control._pack(rows) if residual is None else residual
        source_rows = rows if residual is None else _packed_rows(source, active_rows)
        _gate_ball(lower, upper, report["domains"], gamma, weights[0])
        expected, oracle_energy = control._oracle(rows, gamma, weights, active_rows=active_rows)
        encoded, quote = _rms_plan(gamma, active_rows, coeff) if rms_plan is None else rms_plan
        records, _ = packed._records(encoded, 0, rms_records)
        _packed_coefficients(records, 5 if continuation_plan is None else 2, "RMS")
        values, energies, _ = packed._replay_rms(source, records, REDUCTION_GAIN, active_rows)
        if residual is not None:
            _, oracle_energy = control._rms_oracle(source_rows, gamma)
        packed._check_mixed_energy(
            energies, control._row_preflight(source_rows, active_rows=active_rows), oracle_energy,
        )
        mlp, _ = packed._packed_mlp_replay(source, values[-1], silu, tables, active_rows)
        terminal = np.stack((values[-1], mlp))
        metrics = packed._terminal_metrics(terminal, expected, active_rows)
        if collect_terminal is not None:
            collect_terminal(terminal)
        report.update(metrics, rms_schedule=quote)
        plan_bytes += len(encoded)
    return {
        "status": "fixed-token-pass", "phases": reports, "plan_bytes": plan_bytes,
        "checked_terminal_slots": sum(phase["checked_terminal_slots"] for phase in reports),
        "profile": profile,
        "silu_live_towers": silu_schedule["live_towers"],
    }


def generated_fixture():
    """Signed dense asymmetric matrices and nonuniform signed residuals."""
    rng = np.random.default_rng(976)
    gamma = np.linspace(-1.25, 1.5, control.WIDTH)
    # Dyadic, no zero coefficients and no symmetric/permutation shortcuts.
    values = rng.integers(1, 17, size=(3, control.WIDTH, control.WIDTH))
    weights = values * rng.choice((-1, 1), size=values.shape) / 512
    phases = []
    for prefix, rows in packed.MIXED_PHASES:
        source = control._pack(control._generated_rows([0.015, 0.04, 0.08, 0.14], phase=prefix)[:rows])
        phases.append(FixedTailPhase(prefix, rows, source, source.copy(), source.copy()))
    return CHECKPOINT_TOKENS, tuple(phases), gamma, weights


def provisional_prices():
    """Compare provisional figures to the historical private-reply model."""
    mib = 1 << 20
    plan_bytes = 3_639_916  # The 2d4ad603 64× plan with the same slot and record geometry.
    source_bytes = len(packed.MIXED_PHASES) * control.SLOTS * 8
    payload = 3 * source_bytes + 4 * plan_bytes + 2 * mib
    pair_bytes = 2 * (control.RMS_TOWERS + control.TERMINAL_TOWERS) * mib + 16
    rss_basis = ((640 + 128) * mib + (len(control.ROTATIONS) + 2) * 4 * (54 + 20) * mib
                 + (416 + 320 + 2 * (193 + control.ENTRY_TOWERS) + 1) * mib
                 + (16 << 10) + len(packed.MIXED_PHASES) * pair_bytes)
    baseline = refresh_memory_quote(rss_basis, payload)["estimated_peak_bytes"]
    # The provisional increment has no allocation by owner.
    unowned_allowance = 100 * mib
    estimate = refresh_memory_quote(rss_basis, payload + unowned_allowance)["estimated_peak_bytes"]
    return {
        "status": "modeled only; no trained peak or admission",
        "generated_private_reply_live_towers": 193,
        "provisional_live_towers": control.LIVE_CAP,
        "generated_private_reply_estimated_peak_bytes": baseline,
        "provisional_unowned_allowance_bytes": unowned_allowance,
        "provisional_evaluator_estimated_peak_bytes": estimate,
    }
