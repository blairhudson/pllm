"""Exercise an existing no-key Q54 parser binary with synthetic descriptor payloads."""

import os
import subprocess
from hashlib import blake2b, sha256
from pathlib import Path

import pytest

from examples.benchmarks import openfhe_fixed_upstream as upstream


def test_trained_k4_native_parser(tmp_path):
    executable = os.environ.get("PLLM_OPENFHE_Q54_PARSER")
    if not executable:
        pytest.skip("set PLLM_OPENFHE_Q54_PARSER to an existing q54-parser binary")

    staged, binding, skip = upstream.generated_control()
    candidate = upstream._candidate(
        staged, binding, skip, tail_profile=upstream.TailProfile.CONTINUATION_PRE64,
        refined=True, refined_rms=True, rms_rescale=4, descriptor_k4=True,
    )
    provider, fixture = upstream._split_descriptor_k4_candidate(
        candidate, staged, binding, skip, checked_clear_sha256=sha256(candidate.wire).hexdigest(),
    )
    launch = b"".join((
        bytes.fromhex(binding.sha256),
        blake2b(provider, digest_size=32).digest(),
        blake2b(fixture, digest_size=32).digest(),
        bytes(range(1, 33)),
    ))
    paths = [tmp_path / name for name in ("provider.plan", "client.fixture", "launch")]
    for path, payload in zip(paths, (provider, fixture, launch), strict=True):
        path.write_bytes(payload)

    subprocess.run(
        [Path(executable).resolve(), "check_trained_q54_k4_sealed_parser", *paths],
        check=True, timeout=120,
    )
