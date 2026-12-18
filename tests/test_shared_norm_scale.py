import asyncio
from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest

from pllm.deployment.network import LinkConditions
from pllm.metrics.shared_layer_probe import _fixture, measure_shared_steps
from pllm.metrics.shared_norm_scale_probe import norm_scale_fixture, run_shared_norm_scale_probe
from pllm.metrics.shared_sustained_probe import measure_sustained_arm
from pllm.runtime.shared_mpc import ReferenceDealer, SharedMPCError, reconstruct
from pllm.runtime.shared_norm import NetworkSharedRMSNorm
from pllm.runtime.shared_norm_probe import norm_oracle


def _norm(width):
    norm = _fixture(True)[0].before_attention
    return replace(
        norm, weight=np.resize(np.array([256, -240, 224, -256]), width),
        cancel_weight_factor=True,
    )


def _schedule(norm, shape, bound):
    return norm.exact_truncation_schedule(
        shape, bound, prefix="norm", refine_inverse=True, staircase=True, compact_staircase=True,
    )


@pytest.mark.parametrize("width", [1, 3, 7, 32, 64, 128])
def test_compact_lookup_matches_original_integer_chain_at_every_public_sum(width):
    norm = _norm(width)
    bound = 92
    maximum_sum = width * (bound**2 // 256)
    table = norm._inverse_staircase(maximum_sum, compact=True)
    denominator = 256 << (width - 1).bit_length()
    quotient, remainder = divmod(denominator, width)
    coefficient = quotient + int(2 * remainder > width or (2 * remainder == width and quotient % 2))
    expected_maximum_inverse = 0
    for total in range(maximum_sum + 1):
        index = total * coefficient // denominator
        assert table.mean is not None
        assert index == total * table.mean.coefficient >> table.mean.bits
        statistic = 256 + index
        tangent = 352 + (-96 * statistic) // 256
        expected = tangent * (768 - statistic * (tangent**2 // 256) // 256) // 512
        assert table.last + sum(
            difference * ((index - threshold) >> table.bits)
            for threshold, difference in zip(table.thresholds, table.differences, strict=True)
        ) == expected
        expected_maximum_inverse = max(expected_maximum_inverse, abs(expected))
    assert table.maximum_absolute_inverse == expected_maximum_inverse
    assert table.index_bound <= 33
    assert 1 << table.bits > table.index_bound
    assert norm.staircase_output_bound(bound, compact_staircase=True) == bound


@pytest.mark.asyncio
@pytest.mark.parametrize(("width", "first_values"), [(3, (16, 23, 28)), (128, (0, 16, 23))])
async def test_protected_floors_match_oracle_around_first_change_and_at_endpoints(width, first_values):
    norm = _norm(width)
    bound = 92
    signs = np.where(np.arange(width) % 2 == 0, -1, 1)
    rows = np.array(
        [[0] * width, *[[value, *([16] * (width - 1))] for value in first_values], [bound] * width],
        dtype=np.int64,
    ) * signs
    expected, _ = norm_oracle(rows, norm, True)
    floors = _schedule(norm, rows.shape, bound)
    assert floors[1] == ("norm.staircase_mean_truncate", (len(rows), 1), 10 if width == 3 else 7)
    assert floors[2] == ("norm.staircase_truncate", (len(rows), 15), 6)
    assert floors[-1] == ("norm.weight_truncate", rows.shape, 4)

    async def execute(parties, _, shares):
        return await asyncio.gather(*(NetworkSharedRMSNorm(
            party, norm, prefix="norm", refine_inverse=True, staircase=True, compact_staircase=True,
        ).run(value, signed_bound=bound) for party, value in zip(parties, shares, strict=True)))

    def verify(_, outputs):
        assert all(value.scale == norm.scale for value in outputs)
        np.testing.assert_array_equal(reconstruct(*outputs).view(np.int64), expected)
        return {}

    await measure_shared_steps(
        LinkConditions(latency_ms=0.5), f"compact norm width {width}",
        [(floors, {"norm.square": rows.shape, "norm.normalize": rows.shape})],
        "fss", lambda dealer, _: dealer.split(rows, "rows", scale=256), execute, verify,
    )


def test_compact_schedule_retains_calibration_signed_gaps_and_table_caps():
    norm = _norm(32)
    with pytest.raises(SharedMPCError, match="sum exceeds its supported domain"):
        norm.exact_truncation_schedule((1, 32), 92, prefix="norm", refine_inverse=True, staircase=True)
    with pytest.raises(SharedMPCError, match="calibrated approximation interval"):
        _schedule(norm, (1, 32), 256)
    with pytest.raises(SharedMPCError, match="strict signed gap"):
        _schedule(replace(norm, weight=np.full(32, -(1 << 63), dtype=np.int64)), (1, 32), 92)
    with pytest.raises(SharedMPCError, match="shared tensor shape is too large"):
        _schedule(_norm(3), (1100, 3), 92)  # Comparison tensor only.
    for norm, bound in ((_norm(32), 15), (_norm(1), 92)):
        assert all(name != "norm.staircase_mean_truncate" for name, _, _ in _schedule(
            norm, (1, int(norm.weight.size)), bound,
        ))
    large_scale = replace(
        _norm(32), scale=4096, epsilon=4096, intercept=352 * 16, slope=-96 * 16,
        minimum_statistic=4096, maximum_statistic=6144,
    )
    assert any(name == "norm.staircase_truncate" and bits == 10
               for name, _, bits in _schedule(large_scale, (1, 32), 2047))
    with pytest.raises(SharedMPCError, match="mean exceeds its supported domain"):
        _schedule(large_scale, (1, 32), 2048)


@pytest.mark.asyncio
async def test_compact_staircase_checks_peer_limits_before_multiplying():
    for width, opening_cap, reason in (
        (7, 100, "pure FSS shift width"),
        (32, 31, "peer opening limit"),
    ):
        # No multiply or peer method exists: validation must precede both.
        party = SimpleNamespace(truncation_method="fss", runtime=None, max_opening_elements=opening_cap)
        norm = NetworkSharedRMSNorm(
            party, _norm(width), prefix="norm", refine_inverse=True, staircase=True, compact_staircase=True,
        )
        with pytest.raises(SharedMPCError, match=reason):
            await norm.run(SimpleNamespace(scale=256, shape=(1, width)), signed_bound=92)


@pytest.mark.parametrize("width", [4, 8, 16])
def test_compact_fixture_preserves_weights_and_layer_bounds(width):
    baseline, prompt = norm_scale_fixture(width=width)
    compact, compact_prompt = norm_scale_fixture(width=width, compact_staircase=True)
    np.testing.assert_array_equal(compact_prompt, prompt)
    layers = tuple(replace(layer, compact_norm_staircase=False) for layer in compact.feedback.layers)
    np.testing.assert_equal(asdict(replace(compact, feedback=replace(compact.feedback, layers=layers))), asdict(baseline))
    assert [(layer.bounds, layer.output_bound) for layer in compact.feedback.layers] == [
        (layer.bounds, layer.output_bound) for layer in baseline.feedback.layers
    ]


@pytest.mark.asyncio
async def test_wide_quotes_preserve_refusals_without_issuing_material(monkeypatch):
    def fail_issue(*args, **kwargs):
        pytest.fail("stock quote issued material")

    for name in ("split", "fss_truncation_masks", "multiplication_triples"):
        monkeypatch.setattr(ReferenceDealer, name, fail_issue)
    report = await run_shared_norm_scale_probe(quotes_only=True)
    for case in report["cases"][3:]:
        baseline = case["arms"]["sum"]["quotes"]
        compact = case["arms"]["compact_mean"]["quotes"]
        assert all("sum exceeds its supported domain" in quote["reason"] for quote in baseline.values())
        assert compact["2"]["status"] == "stock_admitted"
        assert compact["2"]["floor_elements"] < 16_384
        assert compact["16"]["reason"] == "exact session aggregate opening budget exceeded"
        assert compact["16"]["floor_elements"] > 16_384


@pytest.mark.asyncio
@pytest.mark.parametrize("width", [32, 64, 128])
async def test_wide_protected_feedback_matches_every_oracle_token_and_kv_prefix(width):
    plan, prompt = norm_scale_fixture(width=width, compact_staircase=True)
    # The SDK compares every selected KV word at both prefix lengths and both tokens
    # against the unchanged greedy integer oracle before returning the digests.
    result = await measure_sustained_arm(LinkConditions(latency_ms=0.5), plan, prompt)
    assert result["tokens"] == [0, 1]
    assert result["kv_words"] == 4 * width
    assert len(set(result["kv_sha256_by_decision"])) == 2
