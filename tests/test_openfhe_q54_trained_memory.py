from dataclasses import replace

import pytest

from examples.benchmarks import openfhe_ckks_continuation as ckks
from examples.benchmarks import openfhe_fixed_upstream as upstream
from pllm.runtime.host_swap import AVAILABLE_SOURCE


@pytest.fixture(scope="module")
def generated_candidate():
    return upstream._checked_generated_candidate(*upstream._generated_composition_operands())


@pytest.fixture(scope="module")
def generated_k4():
    return upstream._checked_generated_candidate(*upstream._generated_composition_operands(), rms_rescale=4)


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


def test_trained_k4_prices_checked_staging_and_caches(generated_k4):
    quote = ckks.trained_delayed_q54_feasibility(generated_k4, rms_rescale=4)
    policy = quote["trained_policy"]
    assert (policy.launch_available_bytes, policy.ongoing_available_bytes, policy.aggregate_rss_bytes) == (
        24 << 30, 16 << 30, 8 << 30,
    )
    assert policy.allowed_swap_growth_bytes == 0
    assert policy.interval_seconds == 0.1
    assert policy.availability_identity == AVAILABLE_SOURCE
    assert quote["required_pressure"] == "normal"
    assert quote["evaluator_threads"] == 1
    assert quote["rms_rescale"] == 4
    assert quote["admission_eligible"] is False
    assert "launch_available_bytes" not in quote
    assert quote["unpriced"]

    prep, live = (quote["phases"][name] for name in ("preparation", "live"))
    assert prep["generated_payload_bytes"] == 459_710_725
    assert prep["estimated_peak_rss_bytes"] == 1_407_580_487
    assert prep["availability_before_phase_bytes"] == 19_575_563_879
    assert live["rss_basis_bytes"] == 5_624_561_664
    assert live["generated_payload_bytes"] == 822_634_992
    assert live["rss_margin_bytes"] == 1_620_187_772
    assert live["estimated_peak_rss_bytes"] == 8_100_938_860
    assert live["rss_room_bytes"] == 488_995_732
    assert live["additional_rss_before_margin_bytes"] == 391_196_585
    for phase in (prep, live):
        assert phase["trained_staging_bytes"] == 32 << 20
        assert phase["checkpoint_cache_bytes"] == 988_114_208
        assert phase["availability_before_phase_bytes"] == (
            policy.ongoing_available_bytes + phase["estimated_peak_rss_bytes"]
            + phase["checkpoint_cache_bytes"] + phase["key_spool_cache_bytes"]
        )
    assert prep["key_spool_cache_bytes"] == 0
    assert live["key_spool_cache_bytes"] == 64 << 20
    assert quote["full_key_spool_cache_bytes"] == 2_793_406_464
    assert quote["minimum_launch_availability_bytes"] == 26_336_031_116
    assert quote["launch_shortfall_at_policy_floor_bytes"] == 566_227_340
    assert quote["minimum_launch_with_full_key_cache_bytes"] == 29_062_328_716

    assert quote["client_comparison_bytes"] == {
        "ideal_terminals": 196_608,
        "delayed_clear_terminals": 196_608,
        "residual_center_and_enclosure": 294_912,
        "phase_assessment_workspace": 262_144,
        "aggregate_diagnostics_workspace": 8_192,
    }
    assert quote["live_comparison_bytes_in_payload"] == 958_464
    assert quote["client_reply_staging_bytes"]["assessment"] == 0
    assert sum(quote["client_reply_staging_bytes"].values()) == 917_793
    assert quote["generated_staged_disk_bytes"] == 3_196_592_446
    assert quote["generated_scratch_reference_bytes"] == 3_196_690_749
    assert quote["minimum_scratch_bytes"] == 3 << 30
    assert quote["scratch_room_at_policy_floor_bytes"] == 24_534_723
    assert "minimum_transfer_seconds" not in quote["transport"]


def test_trained_k4_prices_same_wire_shape_on_hypothetical_wan(generated_k4):
    quote = ckks.trained_delayed_q54_feasibility(generated_k4, rms_rescale=4, wan=True)
    prep, live = (quote["phases"][name] for name in ("preparation", "live"))
    assert prep["estimated_peak_rss_bytes"] == 1_410_201_927
    assert live["estimated_peak_rss_bytes"] == 8_103_560_300
    assert live["rss_room_bytes"] == 486_374_292
    assert live["additional_rss_before_margin_bytes"] == 389_099_433
    assert quote["minimum_launch_availability_bytes"] == 26_338_652_556
    assert quote["launch_shortfall_at_policy_floor_bytes"] == 568_848_780
    assert quote["minimum_launch_with_full_key_cache_bytes"] == 29_064_950_156
    assert quote["minimum_scratch_bytes"] == 3 << 30
    transport = quote["transport"]
    assert transport["conditions"]["download_mbps"] == 100
    assert transport["conditions"]["upload_mbps"] == 40
    assert transport["directed_bytes"] == {"client->evaluator": 3_258_975_419, "evaluator->client": 201_327_070}
    assert transport["total_bytes"] == 3_460_302_489
    assert transport["minimum_transfer_seconds"] == pytest.approx(651.7950838)
    assert quote["admission_eligible"] is False


def test_trained_k4_refuses_cross_profile_and_unbound_candidate(generated_candidate, generated_k4):
    with pytest.raises(ValueError, match="unpriced geometry"):
        ckks.trained_delayed_q54_feasibility(generated_k4)
    with pytest.raises(ValueError, match="clear plan pin"):
        ckks.trained_delayed_q54_feasibility(generated_candidate, rms_rescale=4)
    with pytest.raises(ValueError, match="pinned generated candidate"):
        ckks.trained_delayed_q54_feasibility({"memory": upstream._k4_delayed_memory_prequote(wan=False)},
                                            rms_rescale=4)
    with pytest.raises(ValueError, match="clear plan pin"):
        ckks.trained_delayed_q54_feasibility(replace(generated_k4, wire=b""), rms_rescale=4)
    with pytest.raises(ValueError, match="WAN selection requires a boolean"):
        ckks.trained_delayed_q54_feasibility(generated_k4, rms_rescale=4, wan=1)
    with pytest.raises(ValueError, match="one evaluator thread"):
        ckks.trained_delayed_q54_feasibility(generated_k4, rms_rescale=4, evaluator_threads=4)


@pytest.mark.parametrize("rms_rescale", [True, 4.0, "4", 2, None])
def test_trained_delayed_q54_refuses_unpriced_rms_rescale(rms_rescale):
    with pytest.raises(ValueError, match="RMS rescale 1 or 4"):
        ckks.trained_delayed_q54_feasibility(None, rms_rescale=rms_rescale)


@pytest.mark.parametrize("phase", ["preparation", "live"])
def test_trained_k4_refuses_drift_from_prequote(generated_k4, monkeypatch, phase):
    generated = upstream._generated_k4_continuation_quote(generated_k4)
    staged = generated["preparation"] if phase == "preparation" else generated
    staged["memory"]["rss_basis_bytes"] += 1
    monkeypatch.setattr(upstream, "_generated_k4_continuation_quote", lambda *args, **kwargs: generated)
    with pytest.raises(ValueError, match="reviewed baseline"):
        ckks.trained_delayed_q54_feasibility(generated_k4, rms_rescale=4)
