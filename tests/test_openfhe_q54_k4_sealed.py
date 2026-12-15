"""Offline wire checks for the generated-only Q54 K4 PRE64 split."""

from dataclasses import replace
from hashlib import blake2b, sha256
from struct import pack

import numpy as np
import pytest

from examples.benchmarks import openfhe_fixed_upstream as upstream
from examples.benchmarks import openfhe_six_row_observer as observer


_K4 = dict(tail_profile=upstream.TailProfile.CONTINUATION_PRE64, refined=True, refined_rms=True, rms_rescale=4)
_CLEAR_MANIFEST = b"pllm/ckks-fixed-continuation-pre64-refined-rms-k4-generated-clear/v1\0"
_SEALED_MANIFEST = b"pllm/ckks-fixed-continuation-pre64-refined-rms-k4-generated-sealed/v1\0"


@pytest.fixture(scope="module")
def operands():
    return upstream._generated_composition_operands()


@pytest.fixture(scope="module")
def k4(operands):
    return upstream._checked_generated_candidate(*operands, rms_rescale=4)


def test_generated_k4_split_seals_exact_clear_body_and_preserves_fixture(k4, operands):
    provider, fixture = upstream.generated_k4_sealed_continuation()
    clear = memoryview(k4.wire)
    sealed = memoryview(provider)
    assert clear[:len(_CLEAR_MANIFEST)] == _CLEAR_MANIFEST
    assert sealed[:len(_SEALED_MANIFEST)] == _SEALED_MANIFEST
    assert len(clear) == 107_389_189
    assert sha256(clear).hexdigest() == "ab05b17a02d86efb4440b2a33d9003d6643bf23c3844fc9c3688db39e357a2ba"
    assert len(sealed) == 107_290_886
    assert sha256(sealed).hexdigest() == "3081d61d21e1a61e657fb7646b489f9f95eb3c4031f668ec5c1505846174efea"
    assert blake2b(sealed, digest_size=32).hexdigest() == "5fbca9e65fca10b78efd2cd6ab5c5c297c99cd5a74065704300edfac809e965c"

    header = pack("<4H", 54, 20, 42, 0) + bytes.fromhex(operands[1].sha256)
    clear_pos, sealed_pos = len(_CLEAR_MANIFEST), len(_SEALED_MANIFEST)
    assert clear[clear_pos:clear_pos + len(header)] == sealed[sealed_pos:sealed_pos + len(header)] == header
    clear_pos += len(header)
    sealed_pos += len(header)
    expected_fixture = []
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
    assert clear[clear_pos:] == sealed[sealed_pos:]
    assert sealed[sealed_pos:sealed_pos + len(k4.output)] == k4.output
    assert sealed[sealed_pos + len(k4.output):] == k4.tail_plan.wire()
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
    del provider, sealed

    legacy = upstream._checked_generated_candidate(*operands)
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
