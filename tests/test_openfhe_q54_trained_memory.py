import pytest

from examples.benchmarks import openfhe_ckks_continuation as ckks
from examples.benchmarks import openfhe_fixed_upstream as upstream
from pllm.runtime.host_swap import AVAILABLE_SOURCE


@pytest.fixture(scope="module")
def generated_candidate():
    return upstream._checked_generated_candidate(*upstream._generated_composition_operands())


def test_refined_trained_q54_known_costs_and_policy_gap(generated_candidate):
    quote = ckks.trained_delayed_q54_feasibility(generated_candidate)
    policy = quote["trained_policy"]
    assert policy.launch_available_bytes == 24 << 30
    assert policy.ongoing_available_bytes == 16 << 30
    assert policy.aggregate_rss_bytes == 8 << 30
    assert policy.allowed_swap_growth_bytes == 0
    assert policy.interval_seconds == 0.1
    assert policy.availability_identity == AVAILABLE_SOURCE
    assert quote["required_pressure"] == "normal"
    assert quote["evaluator_threads"] == 1

    preparation, live = (quote["phases"][name] for name in ("preparation", "live"))
    assert preparation == {
        "rss_basis_bytes": 632_799_232,
        "generated_payload_bytes": 460_004_322,
        "trained_staging_bytes": 33_554_432,
        "rss_margin_bytes": 281_589_497,
        "estimated_peak_rss_bytes": 1_407_947_483,
        "rss_room_bytes": 7_181_987_109,
        "additional_rss_before_margin_bytes": 5_745_589_687,
        "checkpoint_cache_bytes": 988_114_208,
        "key_spool_cache_bytes": 0,
        "availability_before_phase_bytes": 19_575_930_875,
    }
    assert live == {
        "rss_basis_bytes": 5_624_561_664,
        "generated_payload_bytes": 822_366_184,
        "trained_staging_bytes": 33_554_432,
        "rss_margin_bytes": 1_620_120_570,
        "estimated_peak_rss_bytes": 8_100_602_850,
        "rss_room_bytes": 489_331_742,
        "additional_rss_before_margin_bytes": 391_465_393,
        "checkpoint_cache_bytes": 988_114_208,
        "key_spool_cache_bytes": 67_108_864,
        "availability_before_phase_bytes": 26_335_695_106,
    }
    assert quote["live_comparison_bytes_in_payload"] == 958_464
    assert quote["minimum_launch_availability_bytes"] == 26_335_695_106
    assert quote["launch_shortfall_at_policy_floor_bytes"] == 565_891_330
    assert quote["minimum_launch_with_full_key_cache_bytes"] == 29_061_992_706
    assert quote["generated_scratch_reference_bytes"] == 3_196_984_346
    assert quote["minimum_scratch_bytes"] == 3 << 30
    assert quote["scratch_room_at_policy_floor_bytes"] == 24_241_126
    assert quote["admission_eligible"] is False
    assert quote["required_evidence"]
    assert "launch_available_bytes" not in quote


def test_refined_trained_q54_wan_charges_both_phases(generated_candidate):
    local = ckks.trained_delayed_q54_feasibility(generated_candidate)
    wan = ckks.trained_delayed_q54_feasibility(generated_candidate, wan=True)
    for name in local["phases"]:
        before, after = local["phases"][name], wan["phases"][name]
        assert after["rss_basis_bytes"] - before["rss_basis_bytes"] == 2 << 20
        assert after["generated_payload_bytes"] == before["generated_payload_bytes"]
        assert after["rss_margin_bytes"] - before["rss_margin_bytes"] == 1 << 19
        assert after["estimated_peak_rss_bytes"] - before["estimated_peak_rss_bytes"] == 5 << 19
    assert wan["minimum_launch_availability_bytes"] - local["minimum_launch_availability_bytes"] == 5 << 19
    assert wan["launch_shortfall_at_policy_floor_bytes"] == 568_512_770
    assert wan["admission_eligible"] is False


@pytest.mark.parametrize("threads", [True, 0, 2])
def test_refined_trained_q54_refuses_unpriced_thread_count(threads):
    with pytest.raises(ValueError, match="one evaluator thread"):
        ckks.trained_delayed_q54_feasibility(None, evaluator_threads=threads)


def test_refined_trained_q54_refuses_drift_from_reviewed_baseline(generated_candidate, monkeypatch):
    generated = upstream._delayed_attention_quote(generated_candidate)
    generated["memory"]["payload_allowance_bytes"] -= generated["client_comparison_bytes"]["ideal_terminals"]
    monkeypatch.setattr(upstream, "_delayed_attention_quote", lambda *args, **kwargs: generated)
    with pytest.raises(ValueError, match="reviewed baseline"):
        ckks.trained_delayed_q54_feasibility(generated_candidate)


def test_refined_trained_q54_refuses_peak_that_only_fits_without_trained_staging(
    generated_candidate, monkeypatch,
):
    generated = upstream._delayed_attention_quote(generated_candidate)
    memory = generated["memory"]
    # Set the generated subtotal to the largest one fitting the shared cap.
    memory = ckks.refresh_memory_quote(4 * ckks.REFRESH_RSS_CAP // 5 - memory["payload_allowance_bytes"],
                                       memory["payload_allowance_bytes"])
    generated["memory"] = memory
    monkeypatch.setattr(upstream, "_delayed_attention_quote", lambda *args, **kwargs: generated)
    monkeypatch.setattr(upstream, "_delayed_live_memory_prequote", lambda **kwargs: memory)
    assert memory["estimated_peak_bytes"] == ckks.REFRESH_RSS_CAP
    with pytest.raises(ValueError, match="8 GiB sampled RSS cap"):
        ckks.trained_delayed_q54_feasibility(generated_candidate)
