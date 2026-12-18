import asyncio
from dataclasses import replace

import numpy as np
import pytest

from pllm.runtime.shared_mpc import ReferenceDealer, SharedMPCError
from pllm.runtime.shared_norm import RMSNormApproximation
from pllm.runtime.shared_norm_probe import run_shared_norm_probe


@pytest.fixture
def approximation():
    return RMSNormApproximation(
        weight=np.array([298, -173, 361, 0, 92, 306, -249, 180], dtype=np.int64),
        intercept=384, slope=-128, epsilon=128, scale=256,
        minimum_statistic=128, maximum_statistic=400, maximum_sampled_relative_error=0.12,
    )


@pytest.fixture
def rows():
    return np.array([[-256, 255, 247, -242, 253, -249, 256, -239],
                     [9, -19, 31, -41, 53, -61, 73, -79]], dtype=np.int64)


def test_protected_norm_exact_and_hybrid_match_newton_oracle_at_signed_inputs(rows, approximation):
    async def compare():
        return [await run_shared_norm_probe(
            rows, approximation, signed_bound=256, refine_inverse=refine, truncation=method,
        ) for refine, method in [(False, "beaver"), (True, "beaver"), (True, "hybrid")]]

    tangent, newton, hybrid = asyncio.run(compare())
    assert tangent.exact_matches == newton.exact_matches == hybrid.exact_matches == rows.size
    assert newton.rmse == hybrid.rmse < tangent.rmse
    assert newton.max_abs_error == hybrid.max_abs_error < tangent.max_abs_error
    assert tangent.shift_widths == (8, 11, 8, 8, 8)
    assert newton.shift_widths == hybrid.shift_widths == (8, 11, 8, 8, 8, 9, 8, 8)
    assert hybrid.shift_methods == ("fss", "hybrid", "fss", "fss", "fss", "fss", "fss", "fss")
    assert tangent.dependent_rounds == 45
    assert newton.dependent_rounds == 73
    assert hybrid.dependent_rounds == 24
    assert newton.truncation_masks_per_party == hybrid.truncation_masks_per_party == 58
    assert newton.core_triples_per_party == hybrid.core_triples_per_party == 38
    assert hybrid.carry_triples_per_party == 6
    assert hybrid.fss_keys_per_party == hybrid.truncation_masks_per_party
    assert hybrid.material_body_bytes_per_party < newton.material_body_bytes_per_party
    assert 0 < hybrid.online_peer_bytes_both_directions < newton.online_peer_bytes_both_directions
    assert hybrid.handshake_bytes_both_directions > 0


def test_pure_fss_matches_beaver_when_all_shifts_fit(rows, approximation):
    rows = rows[:, :4]
    approximation = replace(approximation, weight=approximation.weight[:4])
    results = [asyncio.run(run_shared_norm_probe(
        rows, approximation, signed_bound=256, refine_inverse=True, truncation=method,
    )) for method in ("beaver", "fss")]
    assert results[0].rmse == results[1].rmse
    assert results[1].shift_widths[1] == 10
    assert results[1].carry_triples_per_party == 0


@pytest.mark.parametrize(("bound", "method", "limit", "error"), [
    (255, "beaver", 8_388_608, "inputs exceed declared signed bound"),
    (512, "beaver", 8_388_608, "exceeds calibrated approximation interval"),
    (256, "fss", 8_388_608, "mean_truncate: shift 11 exceeds 10 bits"),
    (256, "hybrid", 2_000, "aggregate material body budget"),
])
def test_admission_rejects_before_issuing_material(
    rows, approximation, monkeypatch, bound, method, limit, error,
):
    def fail(*args, **kwargs):
        pytest.fail("invalid probe must not issue any correlated material")

    for name in ("multiplication_triples", "exact_truncation_masks", "fss_truncation_masks"):
        monkeypatch.setattr(ReferenceDealer, name, fail)
    with pytest.raises(SharedMPCError, match=error):
        asyncio.run(run_shared_norm_probe(
            rows, approximation, signed_bound=bound, refine_inverse=True, truncation=method,
            max_material_bytes_per_party=limit,
        ))


def test_exact_schedule_rejects_gamma_product_outside_signed_gap(rows, approximation):
    approximation = replace(approximation, weight=np.full(8, -(1 << 63), dtype=np.int64))
    with pytest.raises(SharedMPCError, match="strict signed gap"):
        asyncio.run(run_shared_norm_probe(
            rows, approximation, signed_bound=256, refine_inverse=True, truncation="beaver",
        ))
