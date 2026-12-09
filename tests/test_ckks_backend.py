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
