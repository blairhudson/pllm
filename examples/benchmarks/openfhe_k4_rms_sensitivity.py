"""Offline RMSNorm response and cached-value error screen for local serial K4."""

from fractions import Fraction
from itertools import product
from math import isfinite, sqrt, ulp
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from examples.benchmarks import openfhe_fixed_tail_source as source
from examples.benchmarks import openfhe_fixed_upstream as upstream
from examples.benchmarks import openfhe_post_mlp_42 as control
from examples.benchmarks import openfhe_trained_comparison as trained
from pllm.metrics import BenchmarkChecks, SupervisedCheck


# Decoded residual L2 bounds, in absolute token order, from the local
# PRE64 comparison at 19b36a9e. No error directions were retained.
_LOWER = (
    1.8741625133928459e-6, 1.1911913971033134e-7, 5.690030231282023e-8,
    1.1184244960171155e-7, 1.8611797711071514e-6, 1.861324024110167e-6,
)
_RADII = (
    1.8742131463544602e-6, 1.1956344767918784e-7, 5.704760014304854e-8,
    1.121003715373882e-7, 1.861509209300032e-6, 1.861517292288369e-6,
)


def _replay_floor(a, b, total):
    """Minimum ||s*A + B|| for 0 <= s <= 1 from ||A||, ||B||, ||A+B||."""
    if not all(isfinite(x) and x >= 0 for x in (a, b, total)):
        raise ValueError("invalid RMS replay distance")
    scale = max(a, b, total)
    if scale == 0:
        return 0.
    a, b, total = a / scale, b / scale, total / scale
    # Allow rounding in the three separately evaluated row norms.
    if not abs(a - b) - 64 * ulp(1.) <= total <= a + b + 64 * ulp(1.):
        raise ValueError("inconsistent RMS replay distances")
    dot = (total**2 - a**2 - b**2) / 2
    if dot >= 0:
        return scale * b
    if -dot >= a**2:
        return scale * total
    return scale * sqrt(max(0., b**2 - (dot / a)**2))


def replay_budget(report, *, replay_divisor, remainder_divisor):
    """Screen hypothetical error reductions using only an existing trained report."""
    if not all(isfinite(x) and x >= 1 for x in (replay_divisor, remainder_divisor)):
        raise ValueError("invalid RMS error reduction")
    replay = report["rms_residual_replay"]["rows"]
    floors = []
    bounds = []
    padding = 0.
    for phase, (prefix, rows) in zip(report["decoded_terminals"], trained.observer.PHASES, strict=True):
        if (phase["prefix"], phase["rows"]) != (prefix, rows):
            raise ValueError("wrong RMS phase order")
        inactive = phase["max_abs_inactive_by_terminal"][0]
        if not isfinite(inactive) or inactive < 0:
            raise ValueError("invalid RMS padding")
        padding = max(padding, inactive)
        for i, total in zip(range(prefix - rows, prefix), phase["rms_relative_l2_per_row"], strict=True):
            row = replay[i]
            if row["position"] != i:
                raise ValueError("wrong RMS replay order")
            a = row["replay_vs_ideal_relative_l2"]
            b = row["decoded_vs_replay_relative_l2"]
            floors.append(_replay_floor(a, b, total))
            # Do not assume today's cancellation survives a schedule change.
            bounds.append(a / replay_divisor + b / remainder_divisor)
    if len(replay) != len(floors):
        raise ValueError("wrong RMS replay row count")
    return {
        "best_replay_only_relative_l2_per_row": floors,
        "joint_relative_l2_triangle_max": max(bounds),
        "required_padding_divisor": max(1., padding / control.RELATIVE_TARGET),
    }


def _cached_value_screen(anchor, later, upper, lower):
    """Test one fixed token-0 V error, with ideal attention and output projection."""
    # Let A,B be the two projected error vectors. Then E0=A+B,
    # E1=pA+qB and Ei=rA+sB. Eliminate A,B without assuming alignment.
    if max(anchor[0]) <= min(anchor[1]):
        return None  # The heads need not separate at position 1.
    # Each coefficient is linear-fractional in each weight separately.
    # With a fixed denominator sign, absolute maxima occur at box corners.
    alpha = beta = Fraction(0)
    for weights in product(*anchor.T, *later.T):
        p, q, r, s = map(Fraction, weights)
        alpha = max(alpha, abs((p*s - q*r) / (p - q)))
        beta = max(beta, abs((r - s) / (p - q)))
    predicted = alpha * Fraction(upper[0]) + beta * Fraction(upper[1])
    # If each row also has an unrelated error of norm <= d, then
    # lower <= predicted + (1 + alpha + beta) * d, including both anchors.
    other = max(Fraction(0), (Fraction(lower) - predicted) / (1 + alpha + beta))
    return {
        "value_only_l2_upper": float(np.nextafter(float(predicted), np.inf)),
        "observed_l2_lower": lower,
        "other_error_max_l2_lower": max(0., float(np.nextafter(float(other), -np.inf))),
    }


def _response(x, gamma, radius):
    """Measure finite perturbations; estimate the local worst-direction budget."""
    norm = np.linalg.norm
    unit = x / norm(x)
    # RMS(x) = sqrt(width) * gamma * x / sqrt(energy). Divide its
    # derivative by the *unperturbed* output norm for the relative metric.
    energy = x @ x + x.size * control.TRAINED_POST_RMS.epsilon
    jacobian = gamma[:, None] * (np.eye(x.size) - np.outer(x, x) / energy) / norm(gamma * x)
    _, singular, directions = np.linalg.svd(jacobian, full_matrices=False)
    probes = np.stack((unit, -unit, directions[0], -directions[0]))
    baseline, _ = control._rms_oracle(x[None, :], gamma)
    perturbed, _ = control._rms_oracle(x + radius * probes, gamma)
    relative = norm(perturbed - baseline, axis=1) / norm(baseline)
    # For an isotropic displacement of length r, E[dd^T] = r² I / width.
    # The Frobenius norm gives root mean square response, not mean norm.
    isotropic = radius * norm(singular) / np.sqrt(x.size)
    return {
        "residual_l2": radius,
        "radial_relative_l2": float(max(relative[:2])),
        "leading_relative_l2": float(max(relative[2:])),
        "linearized_isotropic_rms_relative_l2": float(isotropic),
        "linearized_residual_l2_budget": float(control.RELATIVE_TARGET / singular[0]),
    }


def local_checks():
    """Use the trained clear budget and checkpoint reader without launching roles."""
    quote = trained.trained_k4_clear_quote()
    policy = trained._priced_policy(quote)

    def measure(resources, work_deadline):
        checkpoint = Path(os.environ["PLLM_K4_SNAPSHOT"])
        pin = os.environ["PLLM_K4_SOURCE_SHA256"]
        if not source._is_sha256(pin) or pin == upstream._GENERATED_OPERAND:
            raise ValueError("trained K4 sensitivity requires an independent trained source digest")
        check = trained._checkpoint_work(checkpoint, resources, policy, work_deadline, quote)
        staged = trained.continuation._trained_weights(
            checkpoint, SimpleNamespace(check=check), checkpoint_pins=trained._CHECKPOINT_PINS,
        )
        check()
        binding = source.FixedTailSource(
            trained.observer.TOKENS, trained.observer.POSITIONS, trained.observer.PHASES, pin,
        )
        phases, attention = source._phases_and_attention(source._bind(staged, binding))
        gamma = staged[4].astype(np.float64)
        rows = []
        for phase in phases:
            active = upstream._packed_rows(phase.residual, phase.rows)
            for position, x in enumerate(active, phase.prefix - phase.rows):
                check()
                rows.append({"position": position, **_response(x, gamma, _RADII[position])})
        check()
        screen = [
            {"position": i, "bounds": _cached_value_screen(
                attention[1][:, :, 0], attention[i][:, :, 0], _RADII[:2], _LOWER[i],
            )}
            for i in range(2, len(attention))
        ]
        return {"rows": rows, "cached_first_value": screen}

    return BenchmarkChecks(
        (SupervisedCheck("k4-rms-sensitivity", measure, quote),), policy, minimum_scratch_disk_bytes=0,
    )
