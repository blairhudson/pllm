import pytest

from examples.benchmarks import openfhe_trained_admission as admission
from examples.benchmarks.openfhe_refresh_roles import (
    _GENERATED_Q54_K4_PRE64_MODE,
    _q54_reply_staging,
    _q54_result_layout,
    refresh_memory_quote,
)
from pllm.deployment.wan import BENCHMARK_WAN


@pytest.fixture
def tiny_generated_shape(monkeypatch):
    """Run real trained feasibility arithmetic without building packed operands."""
    upstream = admission.upstream
    candidate = upstream._Candidate(b"k4", [], b"", None, [], None, None)

    def generated_quote(value, *, wan):
        if type(wan) is not bool:
            raise ValueError("generated Q54 K4 WAN selection requires a boolean")
        if value is not candidate:
            raise ValueError("generated clear plan pin differs")
        return {
            "memory": upstream._k4_delayed_memory_prequote(wan=wan),
            "preparation": upstream._delayed_preparation_quote(wan=wan, rms_rescale=4),
            "key_spool": {"coefficient_bytes_on_disk": 9 * 296 * (1 << 20)},
            "disk_bytes": 3_196_592_446,
            "conservative_disk_bytes": 3_196_690_749,
            "client_comparison_bytes": upstream._delayed_comparison_buffers(),
            "client_reply_staging_bytes": _q54_reply_staging(_q54_result_layout(_GENERATED_Q54_K4_PRE64_MODE)[1], 0),
            "transport": {
                "directed_bytes": dict(upstream._Q54_WAN_DIRECTED_BYTES),
                **({"conditions": BENCHMARK_WAN.to_spec(), "minimum_transfer_seconds": 651.7950838} if wan else {}),
            },
            "unpriced": ("native high-water",),
        }

    monkeypatch.setattr(upstream, "_generated_k4_continuation_quote", generated_quote)
    return candidate


def test_local_quote_prices_checkpoint_handoff_and_live_owners(tiny_generated_shape):
    quote = admission.trained_k4_admission_quote(tiny_generated_shape)
    policy = quote["trained_policy"]
    assert (policy.launch_available_bytes, policy.ongoing_available_bytes, policy.aggregate_rss_bytes) == (
        24 << 30, 16 << 30, 8 << 30,
    )
    assert policy.allowed_swap_growth_bytes == 0
    assert policy.interval_seconds == 0.1
    assert quote["required_pressure"] == "normal"
    assert quote["checkpoint_revision"] == admission.ckks.CHECKPOINT_REVISION
    assert quote["rows_and_prefixes"] == ((4, 4), (1, 5), (1, 6))
    assert not quote["admission_eligible"]
    assert "launch_available_bytes" not in quote

    checkpoint, prep, handoff, live = quote["phases"].values()
    assert checkpoint["rss_owner_bytes"]["retained_fp32_slices"] == 1_206_272
    assert checkpoint["rss_owner_bytes"]["bounded_pread"] == 2 << 20
    assert checkpoint["rss_owner_bytes"]["fp32_conversion"] == 2_490_368
    assert sum(checkpoint["rss_owner_bytes"].values()) == 32 << 20
    assert prep["rss_owner_bytes"]["descriptor_semantic_cut_and_replay_allowance"] == 32 << 20
    assert handoff["rss_owner_bytes"] == {
        **quote["retained_handoff_bytes"], "trained_staging_allocator_retention": 32 << 20,
    }
    assert quote["retained_handoff_bytes"] == {
        "client_fixture": 196_608,
        "ideal_terminals": 196_608,
        "delayed_clear_terminals": 196_608,
        "residual_center_and_enclosure": 294_912,
        "binding_and_report": 1 << 20,
    }
    assert live["rss_owner_bytes"] == {
        "generated_live_payload": 822_634_992,
        "trained_staging_allocator_retention": 32 << 20,
        "binding_and_report": 1 << 20,
    }
    assert live["estimated_peak_rss_bytes"] == 8_102_249_580
    assert live["availability_cache_bytes"] == {
        "checkpoint_shard_and_config": 988_114_208,
        "provider_plan": 107_290_886,
        "client_fixture_file": 196_608,
        "full_key_spool": 2_793_406_464,
    }
    for phase in quote["phases"].values():
        basis = phase["rss_basis_bytes"] + sum(phase["rss_owner_bytes"].values())
        assert phase["rss_margin_bytes"] == (basis + 3) // 4
        peak = basis + phase["rss_margin_bytes"]
        assert phase["estimated_peak_rss_bytes"] == peak
        assert phase["rss_room_bytes"] == policy.aggregate_rss_bytes - peak
        assert phase["minimum_available_before_phase_bytes"] == (
            policy.ongoing_available_bytes + peak + sum(phase["availability_cache_bytes"].values())
        )
    assert quote["minimum_launch_availability_bytes"] == 29_171_126_930
    assert quote["launch_shortfall_at_policy_floor_bytes"] == 3_401_323_154
    assert quote["comparison_bytes_already_in_live_payload"]["phase_assessment_workspace"] == 256 << 10
    assert sum(quote["reply_staging_bytes_already_in_live_basis"].values()) == 917_793
    assert quote["scratch"] == {
        "key_spool_bytes": 2_793_406_464,
        "provider_plan_limit_bytes": 107_290_886,
        "client_fixture_limit_bytes": 196_608,
        "generated_staged_peak_bytes": 3_196_592_446,
        "generated_conservative_peak_bytes": 3_196_690_749,
        "descriptor_clear_manifest_growth_bytes": 1,
        "filesystem_slack_allowance_bytes": 16 << 20,
        "conservative_needed_bytes": 3_213_467_966,
        "minimum_free_bytes": 3 << 30,
    }
    assert "native high-water" in quote["blockers"]
    assert "minimum_transfer_seconds" not in quote["transport"]


def test_wan_is_a_bandwidth_estimate_and_charges_both_phases(tiny_generated_shape):
    local = admission.trained_k4_admission_quote(tiny_generated_shape)
    quote = admission.trained_k4_admission_quote(tiny_generated_shape, wan=True)
    for phase in ("preparation", "live_through_assessment"):
        assert quote["phases"][phase]["rss_basis_bytes"] - local["phases"][phase]["rss_basis_bytes"] == 2 << 20
    assert quote["minimum_launch_availability_bytes"] - local["minimum_launch_availability_bytes"] == 5 << 19
    assert quote["scratch"] == local["scratch"]
    assert not quote["admission_eligible"]
    transport = quote["transport"]
    assert transport["wan_estimate_requested"]
    assert not transport["measured"]
    assert transport["conditions"]["download_mbps"] == 100
    assert transport["conditions"]["upload_mbps"] == 40
    assert transport["minimum_transfer_seconds"] == pytest.approx(651.7950838)


@pytest.mark.parametrize(("options", "error"), [
    ({"evaluator_threads": 2}, "one evaluator thread"),
    ({"wan": 1}, "WAN selection requires a boolean"),
])
def test_unpriced_variants_refuse(tiny_generated_shape, options, error):
    with pytest.raises(ValueError, match=error):
        admission.trained_k4_admission_quote(tiny_generated_shape, **options)


def test_missing_candidate_refuses():
    with pytest.raises(ValueError, match="pinned generated candidate"):
        admission.trained_k4_admission_quote(None)


def test_unpriced_checkpoint_reader_refuses(tiny_generated_shape, monkeypatch):
    monkeypatch.setattr(admission.ckks, "CHECKPOINT_READ_LIMIT", 1)
    with pytest.raises(ValueError, match="locked reader limit"):
        admission.trained_k4_admission_quote(tiny_generated_shape)


def test_unpriced_geometry_refuses_even_before_candidate(monkeypatch):
    monkeypatch.setattr(admission.ckks, "TWO_DECODE_SHAPES", ((4, 4),))
    with pytest.raises(ValueError, match="phase geometry is unpriced"):
        admission.trained_k4_admission_quote(None)


def test_incremental_owner_can_exhaust_rss_even_when_baseline_fits(tiny_generated_shape, monkeypatch):
    upstream = admission.upstream
    payload = upstream._k4_delayed_memory_prequote(wan=False)["payload_allowance_bytes"]
    # Reserve exactly enough upfront for the old quote's entire staging
    # charge, leaving no room for the handoff/report owner that overlaps live.
    basis = 4 * admission.ckks.REFRESH_RSS_CAP // 5 - payload - admission.ckks.TRAINED_STAGING_ALLOWANCE
    monkeypatch.setattr(upstream, "_k4_delayed_memory_prequote", lambda **_: refresh_memory_quote(basis, payload))
    with pytest.raises(ValueError, match="8 GiB sampled RSS cap"):
        admission.trained_k4_admission_quote(tiny_generated_shape)
