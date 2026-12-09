import pytest

from pllm.runtime.ckks_backend import Capability, Profile


def test_admission_requires_both_properties_and_capabilities():
    profile = Profile("test-ckks-v1", 4096, 40, 128, frozenset({Capability.RESIDUAL_ADD}))
    request = dict(slots=4096, scale_bits=40, classical_security_bits=128,
                   capabilities={Capability.RESIDUAL_ADD})
    profile.admit(**request)

    with pytest.raises(ValueError, match="lacks: real-refresh"):
        profile.admit(**(request | {"capabilities": {Capability.RESIDUAL_ADD, Capability.REAL_REFRESH}}))
    for change in ({"slots": 8192}, {"scale_bits": 39}, {"classical_security_bits": 192}):
        with pytest.raises(ValueError, match="numeric requirements"):
            profile.admit(**(request | change))
