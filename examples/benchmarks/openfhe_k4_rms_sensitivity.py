"""Offline directional RMSNorm response at the local serial K4 error scale."""

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from examples.benchmarks import openfhe_fixed_tail_source as source
from examples.benchmarks import openfhe_fixed_upstream as upstream
from examples.benchmarks import openfhe_post_mlp_42 as control
from examples.benchmarks import openfhe_trained_comparison as trained
from pllm.metrics import BenchmarkChecks, SupervisedCheck


# Decoded residual L2 upper bounds, in absolute token order, from
# the local PRE64 comparison at 19b36a9e. These are perturbation sizes only.
_RADII = (
    1.8742131463544602e-6, 1.1956344767918784e-7, 5.704760014304854e-8,
    1.121003715373882e-7, 1.861509209300032e-6, 1.861517292288369e-6,
)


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
        phases = source.enclose_fixed_tail(staged, binding)
        gamma = staged[4].astype(np.float64)
        rows = []
        for phase in phases:
            active = upstream._packed_rows(phase.residual, phase.rows)
            for position, x in enumerate(active, phase.prefix - phase.rows):
                check()
                rows.append({"position": position, **_response(x, gamma, _RADII[position])})
        check()
        return {"rows": rows}

    return BenchmarkChecks(
        (SupervisedCheck("k4-rms-sensitivity", measure, quote),), policy, minimum_scratch_disk_bytes=0,
    )
