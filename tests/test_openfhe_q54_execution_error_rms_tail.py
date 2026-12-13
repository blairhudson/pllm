from decimal import Decimal, localcontext
from fractions import Fraction as F
from math import floor

import numpy as np
import pytest

from examples.benchmarks import openfhe_q54_execution_error_rms_tail as tail


def _decimal(value):
    return Decimal(value.numerator) / Decimal(value.denominator)


def test_provider_pin_rejects_false_matches_cold_and_warm(tmp_path, monkeypatch):
    provider_path = tmp_path / "provider_probe.cpp"
    provider = (tail._NATIVE / provider_path.name).read_bytes()
    (tmp_path / "README.md").write_bytes((tail._NATIVE / "README.md").read_bytes())
    monkeypatch.setattr(tail, "_NATIVE", tmp_path)
    start = b"CryptoContext<DCRTPoly> refresh_context("
    begin = provider.index(start)
    end = provider.index(b"\n}", begin) + 2
    original_context = provider[begin:end]
    changed_context = original_context.replace(b"refresh_context(", b"refresh_context (").replace(
        b"SetSecretKeyDist(UNIFORM_TERNARY)", b"SetSecretKeyDist(SPARSE_TERNARY)",
    )
    ring = b"constexpr uint32_t composed_ring = 131072;"
    variants = (
        provider.replace(start, b"#define UNIFORM_TERNARY SPARSE_TERNARY\n" + start, 1),
        provider.replace(ring, b"// " + ring + b"\nconstexpr auto composed_ring = 65536U;", 1),
        provider[:begin] + b"/*\n" + original_context + b"\n*/\n" + changed_context + provider[end:],
        provider.replace(b"\n", b"\r\n"),
    )

    def reject_before_replay():
        def unexpected(*args, **kwargs):
            pytest.fail("changed provider reached numerical replay")

        with monkeypatch.context() as guard:
            guard.setattr(tail, "audit_supports", unexpected)
            guard.setattr(tail.joint, "secret_limit", unexpected)
            for variant in variants:
                assert variant != provider
                provider_path.write_bytes(variant)
                with pytest.raises(ValueError, match="tail source pin differs"):
                    tail.replay()

    reject_before_replay()
    provider_path.write_bytes(provider)
    warm = tail.replay()
    reject_before_replay()
    provider_path.write_bytes(provider)
    restored = tail.replay()
    assert restored == warm
    assert restored.integer_overlap == (10132, 10163)


def test_exact_joint_limit_and_integer_neighbors():
    report = tail.replay()
    assert report.supports == tail.SupportAudit((4096, 1024, 1024), 4096, 16, 896)
    assert report.first_tail_cap == 10132
    assert report.integer_overlap == (10132, 10163)
    assert type(report.joint_limit) is F
    assert F(10163078128, 10**6) <= report.joint_limit < F(10163078129, 10**6)
    assert [probe.cap for probe in report.probes] == [10000, 10131, 10132, 10163, 10164, 12500]
    assert [probe.arithmetic.passes for probe in report.probes] == [True, True, True, True, False, False]
    assert [probe.bits_lower >= 40 for probe in report.probes] == [False, False, True, True, True, True]
    assert tail.chernoff_bits(10131)[1] < 40 <= tail.chernoff_bits(10132)[0]
    assert all(type(probe.arithmetic.selected_radius) is F for probe in report.probes)
    assert [floor(probe.bits_lower * 1000) for probe in report.probes] == [
        30061, 39954, 40033, 42523, 42604, 381872,
    ]


def test_physical_roots_wrap_and_conjugates():
    roots, mates = tail.root_exponents()
    assert roots[:5].tolist() == [1, 5, 25, 125, 625]
    assert len(set(roots) | set(mates)) == 131072
    assert np.all((roots + mates) == 2 * tail.N)
    assert 5 * int(roots[-1]) % (2 * tail.N) == roots[0]

    # Last replica: the wrapped prefix is in replica zero, not the same
    # physical roots as a destination with identical logical coordinates.
    destination = 15 * 4096 + 4 * 505 + 3
    slots = tail.joint.physical_support(destination, 4)
    assert np.array_equal(slots[:391], np.arange(destination, 15 * 4096 + 4 * 896 + 3, 4))
    assert np.array_equal(slots[391:], np.arange(3, 4 * 505 + 3, 4))
    canonical = set(roots[slots])
    assert len(canonical) == 896 and canonical.isdisjoint(mates[slots])
    assert canonical != set(roots[(slots + 4096) % 65536])

    # Small independently constructed Fourier matrix checks the real/imag
    # normalization and the sign convention in the derivation.
    n = 32
    representatives = np.array([1, 5, 25, 61])
    rows = np.exp(1j * np.pi * representatives[:, None] * np.arange(n) / n)
    real_stacked = np.concatenate((rows.real, rows.imag))
    np.testing.assert_allclose(real_stacked @ real_stacked.T, n / 2 * np.eye(8), atol=1e-12)
    reflected = np.exp(1j * np.pi * (2 * n - representatives)[:, None] * np.arange(n) / n)
    np.testing.assert_allclose(reflected, rows.conj(), atol=1e-12)


def test_directed_log_and_failure_exponent_against_decimal():
    with localcontext() as ctx:
        ctx.prec = 220
        ln2 = Decimal(2).ln()
        assert tail.log_bounds(1) == (0, 0)
        for value in (F(17, 16), F(2), F(23, 9), F(2**32), F(2**61 - 1, 7)):
            lower, upper = tail.log_bounds(value)
            oracle = _decimal(value).ln()
            assert _decimal(lower) < oracle < _decimal(upper)
            assert upper - lower < F("1e-35")
        for cap in tail.CAPS:
            x = Decimal(3 * cap**2) / Decimal(2 * 131072 * 896)
            oracle = 896 * (x - 1 - x.ln()) / ln2 - 12
            lower, upper = tail.chernoff_bits(cap)
            assert _decimal(lower) < oracle < _decimal(upper)
            assert upper - lower < F("1e-33")
    assert tail.chernoff_bits(0) == tail.chernoff_bits(8000) == (0, 0)


@pytest.mark.parametrize("bad", [True, 10132.0, -1, F(-1, 3), "10132", None, np.int64(10132)])
def test_rejects_malformed_caps(bad):
    with pytest.raises(ValueError, match="exact nonnegative rational"):
        tail.chernoff_bits(bad)


def test_rejects_malformed_logs_and_support_destinations():
    for bad in (0, F(1, 2)):
        with pytest.raises(ValueError, match="argument >= 1"):
            tail.log_bounds(bad)
    for destination, rows in ((0, 4), (5, 1), (65536, 4), (4, True), (4, 0)):
        with pytest.raises(ValueError, match="selected physical V slot"):
            tail.joint.physical_support(destination, rows)


def test_provider_and_upstream_source_pins():
    provider = (tail._NATIVE / "provider_probe.cpp").read_bytes()
    readme = (tail._NATIVE / "README.md").read_text()
    tail.check_source(provider, readme)
    for original, changed in (
        (b"composed_ring = 131072", b"composed_ring = 65536"),
        (b"refresh_slots = 4096", b"refresh_slots = 2048"),
        (b"params.SetSecretKeyDist(UNIFORM_TERNARY)", b"params.SetSecretKeyDist(SPARSE_TERNARY)"),
        (b"params->GetSecretKeyDist() == UNIFORM_TERNARY", b"params->GetSecretKeyDist() == SPARSE_TERNARY"),
    ):
        assert original in provider
        with pytest.raises(ValueError, match="tail source pin differs"):
            tail.check_source(provider.replace(original, changed), readme)
    with pytest.raises(ValueError, match="upstream source pin differs"):
        tail.check_source(provider, readme.replace(tail.OPENFHE, "0" * 40))
    with pytest.raises(ValueError, match="expected Q54 provider bytes"):
        tail.check_source(provider.decode(), readme)
