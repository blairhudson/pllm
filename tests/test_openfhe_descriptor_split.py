"""Offline K4 splitting on synthetic staged operands, without role execution."""

from dataclasses import replace
from hashlib import sha256
from struct import pack

import numpy as np
import pytest

from examples.benchmarks import openfhe_fixed_upstream as upstream
from examples.benchmarks import openfhe_six_row_comparison as comparison


@pytest.fixture(scope="module")
def checked():
    staged, binding, skip = upstream.generated_control()
    candidate = upstream._candidate(
        staged, binding, skip, tail_profile=upstream.TailProfile.CONTINUATION_PRE64,
        refined=True, refined_rms=True, rms_rescale=4, descriptor_k4=True,
    )
    comparison._check_refined_packed_schedule(candidate, staged[1], rms_rescale=4, descriptor_k4=True)
    return (candidate, staged, binding, skip), sha256(candidate.wire).hexdigest()


def test_descriptor_split_preserves_provider_regions_and_packs_client_slots(checked):
    args, clear_digest = checked
    candidate, staged, binding, skip = args
    provider, fixture = upstream._split_descriptor_k4_candidate(*args, checked_clear_sha256=clear_digest)
    manifest = b"pllm/ckks-fixed-continuation-pre64-refined-rms-k4-descriptor-sealed/v1\0"
    header = manifest + pack("<4H", 54, 20, 42, 0) + bytes.fromhex(binding.sha256)
    assert len(candidate.wire) == 107_389_190
    assert len(provider) == 107_290_887
    assert len(fixture) == 196_608
    assert provider.startswith(header)
    assert not provider.startswith(upstream._RESCALED_RMS_SEALED)

    provider_view = memoryview(provider)
    cursor = len(header)
    frames = np.frombuffer(fixture, dtype="<f8").reshape(3, 2, upstream.SLOTS)
    for ordinal, ((rows, prefix), (_, rms, qkv, attention, _)) in enumerate(
        zip(upstream.TWO_DECODE_SHAPES, candidate.phases, strict=True)
    ):
        for part in (upstream._phase_metadata(ordinal, rows, prefix), rms, qkv, attention):
            assert provider_view[cursor:cursor + len(part)] == part
            cursor += len(part)
        source = frames[ordinal, 0].reshape(-1, upstream.ROWS)
        residual = frames[ordinal, 1].reshape(-1, upstream.STRIDE)
        active = slice(prefix - rows, prefix)
        np.testing.assert_array_equal(source[:upstream.HIDDEN, :rows], staged[0][active].T)
        np.testing.assert_array_equal(residual[:, :rows], skip[active].T)
        assert not np.any(source[upstream.HIDDEN:]) and not np.any(source[:, rows:])
        assert not np.any(residual[:, rows:])
    for part in (candidate.output, *(rms for rms, _ in candidate.tail_plan.rms), candidate.tail_plan.suffix):
        assert provider_view[cursor:cursor + len(part)] == part
        cursor += len(part)
    assert cursor == len(provider)


@pytest.mark.parametrize("mutation", ["short", "trailing", "legacy", "generated", "sealed"])
def test_descriptor_split_requires_exact_clear_manifest_and_extent(checked, mutation):
    (candidate, *operands), digest = checked
    wire = memoryview(candidate.wire)
    manifests = {
        "legacy": upstream.TailProfile.CONTINUATION_PRE64.value,
        "generated": upstream._RESCALED_RMS_CLEAR,
        "sealed": upstream._RESCALED_RMS_DESCRIPTOR_SEALED,
    }
    if mutation == "short":
        changed = wire[:-1].tobytes()
    elif mutation == "trailing":
        changed = b"".join((wire, b"\0"))
    else:
        changed = b"".join((manifests[mutation], wire[len(upstream._RESCALED_RMS_DESCRIPTOR_CLEAR):]))
    with pytest.raises(ValueError, match="clear manifest, extent or tail differs"):
        upstream._split_descriptor_k4_candidate(replace(candidate, wire=changed), *operands, checked_clear_sha256=digest)


def test_descriptor_split_rejects_coordinated_plan_change_against_checked_digest(checked):
    (candidate, *operands), digest = checked
    replacement = bytes([candidate.wire[-1] ^ 1])
    changed = replace(
        candidate, wire=b"".join((memoryview(candidate.wire)[:-1], replacement)),
        tail_plan=replace(candidate.tail_plan, suffix=candidate.tail_plan.suffix[:-1] + replacement),
    )
    with pytest.raises(ValueError, match="checked clear plan digest differs"):
        upstream._split_descriptor_k4_candidate(changed, *operands, checked_clear_sha256=digest)


@pytest.mark.parametrize(("fault", "reason"), [
    ("source", "packed source or skip differs"),
    ("skip", "split wire parts differ"),
    ("reordered", "split wire parts differ"),
    ("boundary", "packed phase geometry differs"),
])
def test_descriptor_split_rejects_detached_phase_parts(checked, fault, reason):
    (candidate, *operands), digest = checked
    phases = list(candidate.phases)
    source, rms, qkv, attention, skip = phases[-1]
    if fault == "source":
        source = source.copy()
        source[-1] = -0.0  # Same real value and same length, different fixture bytes.
    elif fault == "skip":
        skip = bytes([skip[0] ^ 1]) + skip[1:]
    elif fault == "reordered":
        phases[-1], phases[-2] = phases[-2], phases[-1]
        source, rms, qkv, attention, skip = phases[-1]
    else:
        rms = rms[:-1]
    phases[-1] = (source, rms, qkv, attention, skip)
    with pytest.raises(ValueError, match=reason):
        upstream._split_descriptor_k4_candidate(replace(candidate, phases=phases), *operands, checked_clear_sha256=digest)


def test_descriptor_split_requires_bound_staged_operands_and_independent_skip(checked):
    (candidate, staged, binding, skip), digest = checked
    gamma = staged[1].copy()
    gamma[0] *= -1
    changed_staged = (staged[0], gamma, *staged[2:])
    with pytest.raises(ValueError, match="descriptor operand digest differs"):
        upstream._split_descriptor_k4_candidate(
            candidate, changed_staged, binding, skip, checked_clear_sha256=digest,
        )
    changed_binding = replace(binding, sha256=upstream.descriptor_operand_digest(changed_staged))
    with pytest.raises(ValueError, match="split wire parts differ"):
        upstream._split_descriptor_k4_candidate(
            candidate, changed_staged, changed_binding, skip, checked_clear_sha256=digest,
        )
    bad_skip = skip.copy()
    bad_skip[0, 0] *= -1
    with pytest.raises(ValueError, match="independent skip differs"):
        upstream._split_descriptor_k4_candidate(candidate, staged, binding, bad_skip, checked_clear_sha256=digest)
    with pytest.raises(ValueError, match="position or phase binding differs"):
        upstream._split_descriptor_k4_candidate(
            candidate, staged, replace(binding, phases=binding.phases[::-1]), skip, checked_clear_sha256=digest,
        )


def test_descriptor_split_refuses_generated_operand_and_generated_split_refuses_descriptor(checked):
    (candidate, *_), digest = checked
    operands = upstream._generated_composition_operands()
    with pytest.raises(ValueError, match="cannot substitute the pinned generated operand"):
        upstream._split_descriptor_k4_candidate(candidate, *operands, checked_clear_sha256=digest)
    with pytest.raises(ValueError, match="descriptor K4 is not part of"):
        upstream._split_generated_candidate(candidate, rms_rescale=4)
