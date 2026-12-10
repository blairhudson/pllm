from fractions import Fraction
from itertools import product
import math

import numpy as np
import pytest

from examples.benchmarks.openfhe_post_rms_certificate import (
    PublicSource, _outward_float, _sqrt_bounds, certify_generated, source_digest,
)


def public_tensors(*, cancel=False):
    output = np.zeros((128, 128))
    output[:, 0] = -1 / 64 if cancel else 1 / 2048
    output[:, 64] = 0 if cancel else -1 / 4096
    weights = np.zeros((64, 896))
    if not cancel:
        weights[0, 0] = 1 / 8
    bias = np.zeros(64)
    bias[0] = 1
    return {
        "embeddings": np.stack((np.full(896, 1 / 64), np.full(896, -1 / 64))),
        "gamma": np.linspace(0.75, 1.25, 896),
        "value_weight": weights, "value_bias": bias, "output_weight": output,
    }


def source_for(data):
    return PublicSource(source_digest(*data.values()), len(data["embeddings"]))


def enumerate_oracle(data):
    # Dense independent computation and every vertex of the two attention
    # simplexes on the miniature vocabulary, for every current token.
    x = data["embeddings"]
    z = x * data["gamma"] / np.sqrt(np.mean(x**2, axis=1, keepdims=True) + 1e-6)
    v = z @ data["value_weight"].T + data["value_bias"]
    for current, left, right in product(range(len(x)), repeat=3):
        residual = x[current, :128] + data["output_weight"] @ np.concatenate((v[left], v[right]))
        yield (np.mean(residual**2) + 1e-6) * 64**2


@pytest.mark.parametrize("cancel", [True, False])
def test_generated_certificate_encloses_independent_oracle(cancel):
    data = public_tensors(cancel=cancel)
    source = source_for(data)
    report = certify_generated(source, **data, upstream_error=0)
    lower, upper = report["scaled_energy_bounds"]
    energies = list(enumerate_oracle(data))
    assert lower <= min(energies) <= max(energies) <= upper
    assert report["source"] == {"sha256": source.sha256, "vocabulary_size": 2}
    assert report["profile"]["identity"] == "openfhe-post-rms/generated-v1"
    assert report["geometry"] == {"hidden": 896, "query_heads": 2, "kv_heads": 1, "head_width": 64}
    if cancel:
        assert lower == min(energies) == 1e-6 * 64**2
        assert report["status"] == "not-certified"
    else:
        assert 0.5 <= lower <= upper <= 2
        assert report["status"] == "fits"
        expanded = certify_generated(source, **data, upstream_error=0.25)
        assert expanded["scaled_energy_bounds"][0] < lower < upper < expanded["scaled_energy_bounds"][1]
        assert expanded["status"] == "not-certified"
    assert set(report) == {
        "source", "geometry", "profile", "uniform_upstream_error_l2", "scaled_energy_bounds", "status",
    }


@pytest.mark.parametrize("fault", ["mutated", "incomplete", "nonfinite", "no error", "nonfinite error", "negative error"])
def test_certificate_refuses_unbound_or_missing_facts(fault):
    data = public_tensors()
    source = source_for(data)
    error = 0
    if fault == "mutated":
        data["value_weight"][0, 0] = 0.25
    elif fault == "incomplete":
        data["embeddings"] = data["embeddings"][:-1]
    elif fault == "nonfinite":
        data["gamma"][0] = np.inf
    else:
        error = {"no error": None, "nonfinite error": np.nan, "negative error": -1}[fault]
    with pytest.raises(ValueError, match="public source|uniform upstream"):
        certify_generated(source, **data, upstream_error=error)


def test_square_root_and_output_round_outward():
    for exact in (Fraction(0), Fraction(1, 3), Fraction(1, 2) + Fraction(1, 1 << 100)):
        lo, hi = _sqrt_bounds(exact)
        assert lo**2 <= exact <= hi**2
        assert hi - lo <= Fraction(1, 1 << 80)
        assert Fraction(_outward_float(exact, -1)) <= exact <= Fraction(_outward_float(exact, 1))
    assert _outward_float(Fraction(1) + Fraction(1, 1 << 60), 1) == math.nextafter(1, math.inf)
