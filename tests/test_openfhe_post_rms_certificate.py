from decimal import Decimal, localcontext
from fractions import Fraction
from itertools import product
import math

import numpy as np
import pytest

from examples.benchmarks.openfhe_ckks_continuation import GENERATED_POST_RMS
from examples.benchmarks.openfhe_post_rms_batch import certify_batched, repeated_token_energy_extrema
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


@pytest.mark.parametrize("cancel", [False, True])
@pytest.mark.parametrize("error", [0, 0.25])
def test_batch_encloses_exact_and_preserves_refusal(cancel, error):
    data = public_tensors(cancel=cancel)
    source = source_for(data)
    exact = certify_generated(source, **data, upstream_error=error)
    batch = certify_batched(source, **data, upstream_error=error, batch_rows=1)
    low, high = batch.pop("scaled_energy_bounds")
    exact_low, exact_high = exact.pop("scaled_energy_bounds")
    assert low <= exact_low <= exact_high <= high
    assert batch == exact
    assert certify_batched(source, **data, upstream_error=error)["scaled_energy_bounds"] == [low, high]


def test_batch_encloses_dense_signed_reductions():
    rng = np.random.default_rng(43)
    data = public_tensors()
    data["gamma"] *= rng.choice([-1, 1], size=896)
    for name in ("value_weight", "value_bias", "output_weight"):
        data[name] = rng.uniform(-0.02, 0.02, size=data[name].shape)
    source = source_for(data)
    lo, hi = certify_batched(source, **data, upstream_error=0.005)["scaled_energy_bounds"]
    exact_lo, exact_hi = certify_generated(source, **data, upstream_error=0.005)["scaled_energy_bounds"]
    assert lo <= exact_lo <= exact_hi <= hi


@pytest.mark.parametrize("target", [0.5, 2.0])
def test_batch_interval_endpoints_are_conservative(target):
    data = public_tensors()
    data["output_weight"].fill(0)
    edge = math.sqrt(target / 64**2 - 1e-6)
    for step in (-1, 0, 1):
        value = edge if not step else math.nextafter(edge, math.copysign(math.inf, step))
        data["embeddings"].fill(value)
        source = source_for(data)
        exact = certify_generated(source, **data, upstream_error=0)
        batch = certify_batched(source, **data, upstream_error=0)
        low, high = batch["scaled_energy_bounds"]
        exact_low, exact_high = exact["scaled_energy_bounds"]
        assert low <= exact_low <= exact_high <= high
        assert batch["status"] == "not-certified"


@pytest.mark.parametrize("fault", ["overflow", "nonfinite", "incomplete", "missing error", "changed source", "batch cap"])
def test_batch_refuses_invalid_inputs(fault):
    data = public_tensors()
    error, batch_rows = 0, 1
    if fault == "overflow":
        data["embeddings"][1, 3] = np.finfo(float).max
    source = source_for(data)
    if fault == "nonfinite":
        data["embeddings"][1, 3] = np.nan
    elif fault == "incomplete":
        data["embeddings"] = data["embeddings"][:1]
    elif fault == "missing error":
        error = None
    elif fault == "changed source":
        data["embeddings"][1, 3] = 0
    elif fault == "batch cap":
        batch_rows = 257
    with pytest.raises(ValueError, match="nonfinite|missing|digest|batch size"):
        certify_batched(source, **data, upstream_error=error, batch_rows=batch_rows)


def test_repeated_token_extrema_enclose_independent_signed_oracle():
    data = public_tensors()
    x, gamma, value_weight, value_bias, output_weight = data.values()
    gamma[:2] = [-0.75, 1.25]
    value_weight[:2, :2] = [[1 / 8, -3 / 16], [-1 / 4, -1 / 8]]
    value_bias[1] = -1 / 4
    output_weight[:, [1, 65]] = [1 / 1024, 1 / 4096]
    profile = GENERATED_POST_RMS
    with localcontext() as context:
        context.prec = 80
        epsilon = Decimal.from_float(profile.epsilon)
        energies = []
        for row in x:
            skip = Decimal.from_float(float(row[0]))  # All source channels match.
            rms = (skip * skip + epsilon).sqrt()
            values = [
                Decimal.from_float(float(value_bias[i])) + sum(
                    Decimal.from_float(float(value_weight[i, j] * gamma[j])) * skip / rms
                    for j in range(2)
                )
                for i in range(2)
            ]
            # Output channels also match, so the mean square is one square.
            residual = skip + sum(
                Decimal.from_float(float(output_weight[0, offset + i])) * values[i]
                for offset in (0, 64) for i in range(2)
            )
            energies.append((residual * residual + epsilon) * profile.gain**2)
    bounds = repeated_token_energy_extrema(
        (x[:1], x[1:]), gamma, value_weight, value_bias, output_weight, profile, vocabulary_size=len(x),
    )
    for (lo, hi), oracle in zip(bounds, sorted(energies), strict=True):
        assert Decimal.from_float(lo) <= oracle <= Decimal.from_float(hi)
        assert hi - lo < 1e-10


@pytest.mark.parametrize("size", [0, 1, 3])
def test_repeated_token_scan_requires_complete_vocabulary(size):
    x, *operands = public_tensors().values()
    with pytest.raises(ValueError, match="embedding batch|embedding stream"):
        repeated_token_energy_extrema([x], *operands, GENERATED_POST_RMS, vocabulary_size=size)
