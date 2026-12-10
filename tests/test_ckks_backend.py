import os
from pathlib import Path

import pytest

from pllm.runtime.ckks_backend import Capability, Profile


def test_admission_requires_both_properties_and_capabilities():
    profile = Profile("test-ckks-v1", 4096, 40, 128, frozenset({Capability.RESIDUAL_ADD}))
    request = dict(slots=4096, scale_bits=40, classical_security_bits=128,
                   capabilities={Capability.RESIDUAL_ADD})
    profile.admit(**request)

    for capability in (Capability.REAL_REFRESH, Capability.CKKS_TO_FHEW, Capability.FHEW_TO_CKKS):
        with pytest.raises(ValueError, match=f"lacks: {capability.value}"):
            profile.admit(**(request | {"capabilities": {Capability.RESIDUAL_ADD, capability}}))
    for change in ({"slots": 8192}, {"scale_bits": 39}, {"classical_security_bits": 192}):
        with pytest.raises(ValueError, match="numeric requirements"):
            profile.admit(**(request | change))


def test_every_comparison_profile_is_admitted_before_setup(monkeypatch):
    from examples.benchmarks import qwen_ckks_backend_residual as experiment

    def unexpected_call(*args, **kwargs):
        pytest.fail("profile refusal must precede fixture and backend setup")

    refresh_capable_profile = Profile(
        "test-refresh-v1", experiment.SLOTS, experiment.SCALE_BITS, experiment.SECURITY_BITS,
        frozenset({Capability.RESIDUAL_ADD, Capability.REAL_REFRESH}),
    )
    arms = [(refresh_capable_profile, unexpected_call), (experiment.SEAL, unexpected_call)]
    with pytest.raises(ValueError, match="seal.*lacks: real-refresh"):
        experiment.benchmark(arms, require_refresh=True)


def test_full_refresh_refuses_insufficient_headroom_before_launch(monkeypatch):
    from examples.benchmarks import openfhe_refresh_roles as roles

    def unexpected_launch(*args, **kwargs):
        pytest.fail("refresh roles must not launch before host admission")

    monkeypatch.setattr(roles, "_limited_command", lambda command, gib: command)
    monkeypatch.setattr(Path, "read_text", lambda self: "MemAvailable: 3582192 kB\n")
    monkeypatch.setattr(roles.subprocess, "Popen", unexpected_launch)
    with pytest.raises(ValueError, match="needs 9 GiB"):
        roles.run_roles(Path("probe"), b"")


@pytest.mark.skipif(not os.environ.get("PLLM_OPENFHE_PROBE"), reason="requires the standalone OpenFHE probe")
def test_reduced_refresh_uses_both_roles_and_matches_the_squared_residual():
    import numpy as np

    from examples.benchmarks.openfhe_refresh_roles import run_roles

    probe = Path(os.environ["PLLM_OPENFHE_PROBE"]).resolve()
    operands = np.zeros((2, 2, 256), dtype="<f8")
    operands[0, 0, :224] = (np.arange(224) % 33 - 16) / 128
    operands[0, 1, :224] = (np.arange(224) % 21 - 10) / 256
    operands[1, 0, :77] = -operands[0, 1, :77]
    operands[1, 1, :73] = operands[0, 0, :73]
    reply = run_roles(probe, operands.tobytes(), reduced=True)
    actual = np.frombuffer(reply, dtype="<f8").reshape(2, 256)
    np.testing.assert_allclose(actual, np.square(operands.sum(axis=1)), rtol=0, atol=5e-5)
