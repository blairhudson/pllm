import pytest

from examples.benchmarks import openfhe_trained_admission as admission
from examples.benchmarks.openfhe_refresh_roles import (
    _GENERATED_Q54_K4_PRE64_MODE,
    _q54_reply_staging,
    _q54_result_layout,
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
        comparison = upstream._delayed_comparison_buffers()
        artifacts = {"keys": 9 * 296 * (1 << 20), "provider_plan": upstream._RESCALED_RMS_PROVIDER_PIN[0],
                     "client_fixture": upstream._CLIENT_PIN[0]}
        return {
            "memory": upstream._k4_delayed_memory_prequote(wan=wan),
            "preparation": upstream._delayed_preparation_quote(wan=wan, rms_rescale=4),
            "key_spool": {"coefficient_bytes_on_disk": artifacts["keys"]},
            "disk_artifact_bytes": artifacts,
            "disk_bytes": 3_196_592_446,
            "minimum_scratch_disk_bytes": admission.ckks.TRAINED_LIVE_SCRATCH_FLOOR,
            "ciphertext_spool_live_peak": 295_698_488,
            "ciphertext_spool_phases": [
                {"prefix": 4, "live_bytes": {"append_borrowed_residual": 228_589_600}},
                {"prefix": 5, "live_bytes": {"append_borrowed_residual": 295_698_488}},
                {"prefix": 6, "live_bytes": {"append_terminal_pair": 201_326_664}},
            ],
            "ciphertext_spools": {"raw_kv": 144_703_504, "residual": 41_943_048, "replies": 201_326_664},
            "plan_copy_bytes": dict.fromkeys(
                ("parent_payload", "native_read_buffer", "native_stream", "decoded_tables"), 107_389_189,
            ),
            "allowance_bytes": {"plan_copies": 429_556_756, "process_buffers": 4_146_556,
                                "delayed_comparison_workspace": sum(comparison.values()),
                                "ciphertext_spool_cache": 387_973_216},
            "client_comparison_bytes": comparison,
            "common_bytes": {"client_slot_workspace": 1 << 20},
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
    assert "trained_policy" not in quote
    assert "minimum_launch_availability_bytes" not in quote
    assert quote["checkpoint_revision"] == admission.ckks.CHECKPOINT_REVISION
    assert quote["rows_and_prefixes"] == ((4, 4), (1, 5), (1, 6))
    assert not quote["admission_eligible"]
    prequote = admission.trained_k4_serial_prequote()
    assert {key: quote[key] for key in prequote} == prequote
    assert quote["file_cache_bytes"] == 988_114_208 + 107_290_887 + 387_973_216 + 9 * (296 << 20)
    assert quote["launch_available_bytes"] == 7_618_595_065 + quote["file_cache_bytes"] + (1 << 30)

    checkpoint, prep, handoff, live = quote["phases"].values()
    assert checkpoint["rss_owner_bytes"]["retained_fp32_slices"] == 1_206_272
    assert checkpoint["rss_owner_bytes"]["bounded_pread"] == 2 << 20
    assert checkpoint["rss_owner_bytes"]["fp32_conversion"] == 2_490_368
    assert sum(checkpoint["rss_owner_bytes"].values()) < 32 << 20
    assert prep["rss_owner_bytes"]["descriptor_semantic_cut_and_replay_allowance"] == 32 << 20
    assert prep["rss_owner_bytes"]["descriptor_manifest_growth_two_clear_one_provider"] == 3
    assert handoff["rss_owner_bytes"] == {
        **quote["retained_handoff_bytes"], "trained_staging_allocator_retention": 32 << 20,
    }
    assert quote["retained_handoff_bytes"] == {
        "client_fixture": 196_608,
        "ideal_terminals": 196_608,
        "delayed_clear_terminals": 196_608,
        "residual_center_and_enclosure": 294_912,
        "post_gamma": 1_024,
        "binding_and_report": 1 << 20,
    }
    assert live["rss_owner_bytes"] == {
        "plan_copies": 429_556_760,
        "process_buffers": 4_146_556,
        "delayed_comparison_workspace": 958_464,
        "private_launch_pipes": 1 << 20,
        "post_gamma": 1_024,
        "trained_staging_allocator_retention": 32 << 20,
        "binding_and_report": 1 << 20,
    }
    assert quote["estimated_peak_rss_bytes"] == live["estimated_peak_rss_bytes"] == 6_094_876_052
    assert quote["estimated_peak_rss_with_margin_bytes"] == 7_618_595_065
    for phase in quote["phases"].values():
        basis = phase["rss_basis_bytes"] + sum(phase["rss_owner_bytes"].values())
        assert phase["rss_margin_bytes"] == (basis + 3) // 4
        assert phase["estimated_peak_rss_bytes"] == basis
        assert phase["estimated_peak_rss_with_margin_bytes"] == basis + phase["rss_margin_bytes"]
    assert quote["comparison_bytes_already_in_live_payload"]["phase_assessment_workspace"] == 256 << 10
    assert sum(quote["reply_staging_bytes_already_in_live_basis"].values()) == 917_793
    assert quote["scratch"] == {
        "key_spool_bytes": 2_793_406_464,
        "provider_plan_limit_bytes": 107_290_887,
        "client_fixture_limit_bytes": 196_608,
        "ciphertext_spool_peak_bytes": 295_698_488,
        "estimated_peak_bytes": 3_196_592_447,
        "minimum_free_bytes_after_staging": 3 << 30,
        "minimum_free_bytes_before_staging_same_filesystem": (3 << 30) + 107_290_887 + 196_608,
        "payload_headroom_at_scratch_floor_bytes": (3 << 30) - 3_196_592_447,
    }
    assert quote["host_file_cache_outside_process_rss_bytes"] == {
        "checkpoint_shard_and_config": 988_114_208,
        "staged_provider_plan": 107_290_887,
        "ciphertext_spools": 387_973_216,
        "key_spool_with_darwin_cache_hints": 64 << 20,
        "key_spool_if_fully_cached": 2_793_406_464,
    }
    assert "native high-water" in quote["blockers"]
    assert "minimum_transfer_seconds" not in quote["transport"]


def test_clear_quote_matches_offline_phases_without_native_plan(tiny_generated_shape, monkeypatch):
    full = admission.trained_k4_admission_quote(tiny_generated_shape)
    monkeypatch.setattr(admission.upstream, "_generated_k4_continuation_quote",
                        lambda *a, **kw: pytest.fail("unexpected native plan"))
    clear = admission.trained_k4_clear_quote()
    pin = admission.trained_k4_pin_quote()
    assert pin["rss_owner_bytes"] == clear["phases"]["checkpoint"]["rss_owner_bytes"]
    for quote in (pin, clear):
        assert quote["file_cache_bytes"] == 988_114_208
        assert quote["launch_available_bytes"] == (
            quote["estimated_peak_rss_with_margin_bytes"] + 988_114_208 + (1 << 30)
        )
    assert pin["launch_available_bytes"] < clear["launch_available_bytes"] < full["launch_available_bytes"]
    for name in ("checkpoint", "preparation"):
        assert clear["phases"][name] == full["phases"][name]
    offline = clear["phases"]["handoff"]
    assert "post_gamma" not in offline["rss_owner_bytes"]
    assert full["phases"]["handoff"] == admission._phase(
        offline["rss_basis_bytes"], {**offline["rss_owner_bytes"], "post_gamma": 1_024},
    )
    assert clear["estimated_peak_rss_with_margin_bytes"] == full["phases"]["preparation"][
        "estimated_peak_rss_with_margin_bytes"
    ]
    assert "scratch" not in clear and "checkpoint_token_ids" not in clear


def test_wan_is_a_bandwidth_estimate_and_charges_both_phases(tiny_generated_shape):
    local = admission.trained_k4_admission_quote(tiny_generated_shape)
    quote = admission.trained_k4_admission_quote(tiny_generated_shape, wan=True)
    for phase in ("preparation", "live_through_assessment"):
        assert quote["phases"][phase]["rss_basis_bytes"] - local["phases"][phase]["rss_basis_bytes"] == 2 << 20
    assert quote["estimated_peak_rss_bytes"] - local["estimated_peak_rss_bytes"] == 2 << 20
    assert quote["estimated_peak_rss_with_margin_bytes"] - local["estimated_peak_rss_with_margin_bytes"] == 5 << 19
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


def test_cache_cannot_hide_process_owners(tiny_generated_shape, monkeypatch):
    upstream = admission.upstream
    generated = upstream._generated_k4_continuation_quote(tiny_generated_shape, wan=False)
    generated["allowance_bytes"]["process_buffers"] -= 1
    generated["allowance_bytes"]["ciphertext_spool_cache"] += 1
    monkeypatch.setattr(upstream, "_generated_k4_continuation_quote", lambda *args, **kwargs: generated)
    with pytest.raises(ValueError, match="spool and payload accounting differ"):
        admission.trained_k4_admission_quote(tiny_generated_shape)


@pytest.mark.parametrize(("ledger", "error"), [
    ("disk_artifact_bytes", "scratch accounting differs"),
    ("ciphertext_spool_live_peak", "scratch accounting differs"),
    ("minimum_scratch_disk_bytes", "reviewed scratch floor"),
    ("client_reply_staging_bytes", "reviewed baseline"),
    ("common_bytes", "reviewed baseline"),
])
def test_quote_rejects_supervisor_budget_drift(tiny_generated_shape, monkeypatch, ledger, error):
    upstream = admission.upstream
    generated = upstream._generated_k4_continuation_quote(tiny_generated_shape, wan=False)
    value = generated[ledger]
    if isinstance(value, dict):
        key = next(iter(value))
        value[key] = 1
    else:
        generated[ledger] = value - 1
    monkeypatch.setattr(upstream, "_generated_k4_continuation_quote", lambda *args, **kwargs: generated)
    with pytest.raises(ValueError, match=error):
        admission.trained_k4_admission_quote(tiny_generated_shape)


def test_estimate_reports_cost_even_above_admission_cap(tiny_generated_shape, monkeypatch):
    monkeypatch.setattr(admission, "_HANDOFF_REPORT_WORKSPACE", 3 << 30)
    quote = admission.trained_k4_admission_quote(tiny_generated_shape)
    assert quote["estimated_peak_rss_bytes"] > admission.ckks.REFRESH_RSS_CAP
    assert not quote["admission_eligible"]
