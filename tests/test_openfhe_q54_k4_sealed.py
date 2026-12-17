"""Offline wire checks for the generated-only Q54 K4 PRE64 split."""

import re
from dataclasses import replace
from hashlib import blake2b, sha256
from pathlib import Path
from struct import pack

import numpy as np
import pytest

from examples.benchmarks import openfhe_ckks_continuation as continuation
from examples.benchmarks import openfhe_fixed_upstream as upstream
from examples.benchmarks import openfhe_six_row_observer as observer


_K4 = dict(tail_profile=upstream.TailProfile.CONTINUATION_PRE64, refined=True, refined_rms=True, rms_rescale=4)
_CLEAR_MANIFEST = b"pllm/ckks-fixed-continuation-pre64-refined-rms-k4-generated-clear/v1\0"
_SEALED_MANIFEST = b"pllm/ckks-fixed-continuation-pre64-refined-rms-k4-generated-sealed/v1\0"
_NATIVE = Path(__file__).resolve().parents[1] / "benchmarks/native/openfhe_refresh"


def _native_pin(source, name):
    match = re.search(rf'{name}\[\]\s*=\s*"([0-9a-f]{{64}})"', source)
    assert match is not None
    return match[1]


def _digest(data):
    return blake2b(data, digest_size=32).hexdigest()


@pytest.fixture(scope="module")
def operands():
    return upstream._generated_composition_operands()


@pytest.fixture(scope="module")
def k4(operands):
    return upstream._checked_generated_candidate(*operands, rms_rescale=4)


def test_generated_k4_split_seals_exact_clear_body_and_preserves_fixture(k4, operands, tmp_path_factory):
    """Emit the pinned provider-only input for check_generated_q54_k4_sealed_parser."""
    provider, fixture = upstream.generated_k4_sealed_continuation()
    native = (_NATIVE / "q54_k4_sealed_plan.inc").read_text()
    clear = memoryview(k4.wire)
    sealed = memoryview(provider)
    assert clear[:len(_CLEAR_MANIFEST)] == _CLEAR_MANIFEST
    assert sealed[:len(_SEALED_MANIFEST)] == _SEALED_MANIFEST
    assert len(clear) == 107_389_189
    assert sha256(clear).hexdigest() == "ab05b17a02d86efb4440b2a33d9003d6643bf23c3844fc9c3688db39e357a2ba"
    assert len(sealed) == 107_290_886
    assert sha256(sealed).hexdigest() == "3081d61d21e1a61e657fb7646b489f9f95eb3c4031f668ec5c1505846174efea"
    provider_cpp = (_NATIVE / "provider_probe.cpp").read_text()
    native_pin = provider_cpp.split("q54_k4_sealed_digest{", 1)[1].split("};", 1)[0]
    assert _digest(sealed) == bytes(int(word, 16) for word in native_pin.split(",") if word.strip()).hex() == (
        "5fbca9e65fca10b78efd2cd6ab5c5c297c99cd5a74065704300edfac809e965c"
    )
    assert f'q54_k4_sealed_manifest[] = "{_SEALED_MANIFEST[:-1].decode()}";' in native
    assert f"q54_k4_sealed_bytes = {len(sealed)};" in provider_cpp

    header = pack("<4H", 54, 20, 42, 0) + bytes.fromhex(operands[1].sha256)
    clear_pos, sealed_pos = len(_CLEAR_MANIFEST), len(_SEALED_MANIFEST)
    assert clear[clear_pos:clear_pos + len(header)] == sealed[sealed_pos:sealed_pos + len(header)] == header
    clear_pos += len(header)
    sealed_pos += len(header)
    expected_fixture = []
    gammas, diagonals = [], []
    for ordinal, ((rows, prefix), (source, rms, qkv, attention, skip)) in enumerate(
        zip(upstream.TWO_DECODE_SHAPES, k4.phases, strict=True)
    ):
        for piece in (upstream._phase_metadata(ordinal, rows, prefix), rms, qkv, attention):
            assert clear[clear_pos:clear_pos + len(piece)] == sealed[sealed_pos:sealed_pos + len(piece)] == piece
            clear_pos += len(piece)
            sealed_pos += len(piece)
        assert clear[clear_pos:clear_pos + upstream.SLOTS * 8] == skip
        clear_pos += len(skip)
        expected_fixture.extend((source.astype("<f8", copy=False).tobytes(), skip))
        gammas.append(_digest(rms[-upstream.SLOTS * 8:]))
        diagonal_bytes = 2 * upstream.TILE_WIDTH**2 * rows * 8
        assert len(qkv) - diagonal_bytes == 2 * upstream.SLOTS * 8
        diagonals.append(_digest(memoryview(qkv)[:diagonal_bytes]))
    rounding = (_NATIVE / "q54_rms_rounding.h").read_text()
    for name, pins in (("gamma_pins", gammas), ("diagonal_pins", diagonals)):
        match = re.search(rf"{name}\{{\{{(.*?)\}}\}};", rounding, re.S)
        assert match is not None
        assert re.findall(r'"([0-9a-f]{64})"', match[1]) == pins
    assert clear[clear_pos:] == sealed[sealed_pos:]
    tail = k4.tail_plan.wire()
    assert sealed[sealed_pos:sealed_pos + len(k4.output)] == k4.output
    assert sealed[sealed_pos + len(k4.output):] == tail
    assert f"q54_k4_tail_bytes = {len(tail)};" in native
    assert _digest(k4.output) == _native_pin(native, "q54_k4_output_pin")
    assert _digest(tail) == _native_pin(native, "q54_k4_tail_pin")
    assert sha256(tail).hexdigest() == upstream._CONTINUATION_TAIL
    assert fixture == b"".join(expected_fixture)
    assert len(fixture) == 196_608
    assert sha256(fixture).hexdigest() == "98b0a0c200a8301320b6ac490215ce45548935d1f546d494f997a92df9038745"
    assert blake2b(fixture, digest_size=32).hexdigest() == "ca44d0ca9cafeda3534c892b443357d6c311cab241dd7d460958f3e89e56d53c"
    with pytest.raises(ValueError, match="provider plan pin differs"):
        upstream._require_generated_payload(provider, upstream._PROVIDER_PIN, "provider plan")
    changed_provider = b"".join((sealed[:-1], bytes((sealed[-1] ^ 1,))))
    with pytest.raises(ValueError, match="provider plan pin differs"):
        upstream._require_generated_payload(changed_provider, upstream._RESCALED_RMS_PROVIDER_PIN, "provider plan")
    del changed_provider
    (tmp_path_factory.getbasetemp() / "provider-k4-sealed.plan").write_bytes(provider)
    del provider, sealed

    legacy = upstream._checked_generated_candidate(*operands)
    assert k4.output == legacy.output
    assert tail == legacy.tail_plan.wire()
    legacy_plan, legacy_fixture = upstream._split_generated_candidate(legacy)
    assert legacy_fixture == fixture
    assert legacy_plan.startswith(upstream._SEALED_MANIFEST)
    with pytest.raises(ValueError, match="clear plan pin differs"):
        upstream._split_generated_candidate(legacy, rms_rescale=4)
    with pytest.raises(ValueError, match="clear plan pin differs"):
        upstream._split_generated_candidate(k4)
    with pytest.raises(ValueError, match="provider plan pin differs"):
        upstream._require_generated_payload(legacy_plan, upstream._RESCALED_RMS_PROVIDER_PIN, "provider plan")


def test_matching_descriptor_body_is_equal_but_cannot_be_sealed(k4, operands):
    descriptor = upstream._candidate(*operands, descriptor_k4=True, **_K4)
    manifest = upstream._RESCALED_RMS_DESCRIPTOR_CLEAR
    assert descriptor.wire.startswith(manifest)
    assert memoryview(descriptor.wire)[len(manifest):] == memoryview(k4.wire)[len(_CLEAR_MANIFEST):]
    for factor in (1, 4):
        with pytest.raises(ValueError, match="descriptor K4 is not part of"):
            upstream._split_generated_candidate(descriptor, rms_rescale=factor)


def test_observer_seed_643_is_a_distinct_descriptor_operand(operands):
    staged, binding, skip = operands
    observer_staged = observer._generated_operands(upstream, np, 643)
    observer_digest = upstream.descriptor_operand_digest(observer_staged)
    assert observer_digest != binding.sha256
    assert np.array_equal(staged[3] * 32, observer_staged[3])
    matched = (*observer_staged[:3], observer_staged[3] / 32, *observer_staged[4:])
    assert upstream.descriptor_operand_digest(matched) == binding.sha256
    with pytest.raises(ValueError, match="operand digest differs"):
        upstream._checked_generated_candidate(observer_staged, replace(binding, sha256=observer_digest), skip,
                                              rms_rescale=4)
    with pytest.raises(ValueError, match="operand digest differs"):
        upstream._checked_generated_candidate(observer_staged, binding, skip, rms_rescale=4)


@pytest.mark.parametrize("mutation", ["truncated", "body-byte", "descriptor-tag", "sealed-tag", "legacy-tag"])
def test_split_rejects_mutated_clear_wire(k4, mutation):
    wire = memoryview(k4.wire)
    if mutation == "truncated":
        changed = bytes(wire[:-1])
    elif mutation == "body-byte":
        changed = b"".join((wire[:-1], bytes((wire[-1] ^ 1,))))
    else:
        manifest = {
            "descriptor-tag": upstream._RESCALED_RMS_DESCRIPTOR_CLEAR,
            "sealed-tag": _SEALED_MANIFEST,
            "legacy-tag": upstream.TailProfile.CONTINUATION_PRE64.value,
        }[mutation]
        changed = b"".join((manifest, wire[len(_CLEAR_MANIFEST):]))
    with pytest.raises(ValueError, match="clear plan pin differs|descriptor K4 is not part of"):
        upstream._split_generated_candidate(replace(k4, wire=changed), rms_rescale=4)


@pytest.mark.parametrize(("component", "error"), [(0, "client fixture pin differs"), (1, "wire parts differ"),
                                                  (4, "skip boundary differs")])
def test_split_rejects_detached_phase_pieces(k4, component, error):
    phase = list(k4.phases[0])
    if component == 0:
        phase[component] = np.zeros_like(phase[component])
    else:
        phase[component] = phase[component][:-1]
    changed = replace(k4, phases=[tuple(phase), *k4.phases[1:]])
    with pytest.raises(ValueError, match=error):
        upstream._split_generated_candidate(changed, rms_rescale=4)


def test_generated_k4_quote_prices_exact_offline_geometry(k4):
    quote = upstream._generated_k4_continuation_quote(k4)
    mib = 1 << 20
    assert quote["scope"] == "offline generated K4 PRE64 estimate only; no role admission"
    assert quote["pins"]["provider"] == upstream._RESCALED_RMS_PROVIDER_PIN
    assert quote["pins"]["fixture"] == upstream._CLIENT_PIN
    assert quote["pins"]["clear_sha256"] == sha256(k4.wire).hexdigest()
    assert [(phase["rows"], phase["prefix"]) for phase in quote["phases"]] == [(4, 4), (1, 5), (1, 6)]
    for phase, (_, norm, _, attention, _) in zip(quote["phases"], k4.phases, strict=True):
        assert phase["input_norm"] == {
            "operations": 102, "ssa_values": 103, "packed_bytes": 721_598,
            "coefficient_bytes": 720_984, "sha256": sha256(norm).hexdigest(),
        }
        assert phase["attention"] == {
            "operations": 143, "ssa_values": 146, "packed_bytes": 164_972,
            "coefficient_bytes": 164_112, "sha256": sha256(attention).hexdigest(),
        }
    assert quote["eager_stage_towers"]["input_rms"] == 505
    assert quote["eager_stage_towers"]["attention_with_coowners"] == 312
    assert quote["refined_owner_bounds"] == {"input_rms": 569, "attention_with_coowners": 450}
    assert quote["stage_towers"]["input_rms"] == 634
    assert quote["stage_towers"]["attention_with_coowners"] == 488
    assert quote["stage_towers"]["qkv_dense"] == 11 * 46 + 44
    assert quote["raw_kv_owner_towers"] == {"restore_append": 224, "prefix_drop": 223}
    assert quote["allowance_bytes"]["refined_parser_subprogram_buffers"] == 2 * 721_598
    assert quote["allowance_bytes"]["delayed_attention_remap"] == mib
    assert quote["remap_byte_bound"] == 618_672
    assert set(quote["plan_copy_bytes"].values()) == {107_389_189}
    assert quote["preparation"]["stage_bytes"]["reference_replay"]["refined_interval_values"] == 146 * 2 * 32_768
    assert quote["preparation"]["stage_bytes"]["provider_split"]["sealed_provider"] == 107_290_886
    assert quote["key_spool"]["read_bytes"] == 36 * 296 * mib
    assert quote["ciphertext_spool_live_peak"] == 282 * mib + 56
    assert quote["ciphertext_spool_phases"][-1]["live_bytes"]["append_terminal_pair"] == 192 * mib + 72
    assert quote["allowance_bytes"]["ciphertext_spool_cache"] == 370 * mib + 96
    assert quote["disk_bytes"] == 3_196_592_446
    assert quote["conservative_disk_bytes"] == 3_196_690_749
    assert quote["memory"] == upstream._k4_delayed_memory_prequote(wan=False)
    assert quote["memory"]["estimated_peak_bytes"] == 8_058_995_820
    assert quote["memory"]["launch_available_bytes"] == 9_385_903_339
    assert quote["headroom"] == {
        "sampled_rss_cap_minus_estimated_peak_bytes": 530_938_772,
        "scratch_floor_minus_conservative_disk_bytes": 24_534_723,
        "launch_available_increase_over_mode8_bytes": 1_803_995,
    }
    assert "minimum_transfer_seconds" not in quote["transport"]
    assert quote["unpriced"]
    with pytest.raises(ValueError, match="remap has unpriced geometry"):
        upstream._delayed_attention_quote(k4)
    with pytest.raises(ValueError, match="packed schedule drift"):
        upstream._sealed_continuation_quote(k4)


def test_compact48_prices_all_three_phases_and_live_rotation_temporaries(k4, monkeypatch):
    monkeypatch.setattr(upstream, "_checked_generated_candidate", lambda *args, **kwargs: k4)
    quote = upstream.compact48_k4_estimate()
    mib = 1 << 20
    key = 414 * mib
    spool = quote["key_spool"]
    assert spool["stage_key_counts"] == [[4, 2, 4, 4, 3]] * 3
    assert spool["coefficient_bytes_on_disk"] == 6 * key
    assert spool["read_bytes"] == (9 + 6 + 6) * key
    assert spool["reload_bytes"] == 15 * key
    assert quote["evaluation_owners"]["installed_keys"] == 4 * key
    assert quote["evaluation_owners"]["key_import_or_hybrid_scratch"] == key
    baseline = upstream._sealed_owner_quote(k4, rms_rescale=4)["stage_coefficient_bytes"]
    extra = {name: (size - baseline[name]) // (2 * mib) for name, size in quote["stage_coefficient_bytes"].items()}
    assert {name: towers for name, towers in extra.items() if towers} == {
        "input_rms": 54, "repack": 44, "attention_with_coowners": 43, "tail_rms": 20,
    }
    assert quote["conservative_disk_bytes"] == 3_007_947_069 < quote["minimum_scratch_disk_bytes"]
    assert quote["memory"]["estimated_peak_bytes"] == 7_809_959_020 < upstream.REFRESH_RSS_CAP
    assert quote["unpriced"]


@pytest.mark.parametrize("chain", [(256,) * 7, (2048,)])
def test_compact48_refuses_wrong_shift_or_missing_physical_key(k4, monkeypatch, chain):
    monkeypatch.setitem(continuation.COMPACT_ROTATION_CHAINS, 2048, chain)
    with pytest.raises(ValueError, match="physical key basis"):
        upstream._sealed_owner_quote(k4, rms_rescale=4, compact48=True)


def test_generated_k4_quote_prices_shaped_transport_and_binds_assessment(k4):
    quote = upstream._generated_k4_continuation_quote(k4, wan=True)
    assert quote["memory"] == upstream._k4_delayed_memory_prequote(wan=True)
    assert quote["memory"]["estimated_peak_bytes"] == 8_061_617_260
    assert quote["memory"]["launch_available_bytes"] == 9_388_524_779
    transport = quote["transport"]
    assert transport["directed_bytes"] == {"client->evaluator": 3_258_975_419, "evaluator->client": 201_327_070}
    assert transport["total_bytes"] == 3_460_302_489
    assert transport["conditions"]["download_mbps"] == 100
    assert transport["conditions"]["upload_mbps"] == 40
    assert transport["minimum_transfer_seconds"] == pytest.approx(651.7950838)
    assessment = quote["client_slot_workspace_bytes"] - sum(quote["client_reply_staging_bytes"].values())
    full = upstream._generated_k4_continuation_quote(k4, wan=True, assessment_bytes=assessment)
    assert sum(full["client_reply_staging_bytes"].values()) == quote["client_slot_workspace_bytes"]
    assert full["memory"] == quote["memory"]
    for invalid in (True, -1, assessment + 1):
        with pytest.raises(ValueError, match="assessment exceeds"):
            upstream._generated_k4_continuation_quote(k4, assessment_bytes=invalid)
    with pytest.raises(ValueError, match="WAN selection requires a boolean"):
        upstream._generated_k4_continuation_quote(k4, wan=1)


def test_generated_k4_quote_rejects_geometry_custody_and_prequote_drift(k4, monkeypatch):
    phases = [k4.quotes[0] | {"prefix": 5}, *k4.quotes[1:]]
    with pytest.raises(ValueError, match="phase quote geometry differs"):
        upstream._generated_k4_continuation_quote(replace(k4, quotes=phases))
    phases[0] = k4.quotes[0] | {"attention": k4.quotes[0]["attention"] | {"operations": 136}}
    with pytest.raises(ValueError, match="packed phase quote differs"):
        upstream._generated_k4_continuation_quote(replace(k4, quotes=phases))
    tail = k4.tail_ownership | {"dense_stage_towers": 1}
    with pytest.raises(ValueError, match="tail ownership quote differs"):
        upstream._generated_k4_continuation_quote(replace(k4, tail_ownership=tail))
    with pytest.raises(ValueError, match="delayed spool cadence differs"):
        upstream._generated_k4_continuation_quote(k4, phase_events=upstream._Q54_DELAYED_SPOOL_EVENTS[::-1])
    with pytest.raises(ValueError, match="clear plan pin differs"):
        upstream._generated_k4_continuation_quote(replace(k4, wire=b""))
    prequote = upstream._k4_delayed_memory_prequote(wan=False)
    monkeypatch.setattr(upstream, "_k4_delayed_memory_prequote", lambda **kwargs: prequote | {"launch_available_bytes": 0})
    with pytest.raises(ValueError, match="differs from offline prequote"):
        upstream._generated_k4_continuation_quote(k4)
