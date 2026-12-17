"""Read-only pricing for one layer-0 Qwen K4 PRE64 4/1/1 request on Darwin.

The generated candidate must already exist; validating its pins can materialize
the generated split. Run this calculation separately from the trained owner
tree, before opening descriptors. It does not sample resources or grant work.
"""

from examples.benchmarks import openfhe_ckks_continuation as ckks
from examples.benchmarks import openfhe_fixed_upstream as upstream
from examples.benchmarks.openfhe_refresh_roles import (
    _GENERATED_Q54_K4_PRE64_MODE,
    _TRAINED_Q54_LAUNCH_PIPE_BYTES,
    _q54_reply_staging,
    _q54_result_layout,
    refresh_rss_margin,
)


_MIB = 1 << 20
_INTERMEDIATE_WIDTH = 4864
# Python-side allowances, not measured high-water marks or allocator limits.
_CHECKPOINT_METADATA = 16 * _MIB
_DESCRIPTOR_REPLAY_WORKSPACE = 32 * _MIB
_HANDOFF_REPORT_WORKSPACE = _MIB
_POST_GAMMA_BYTES = 8 * ckks.WIDTH
_RETAINED_COMPARISON = ("ideal_terminals", "delayed_clear_terminals", "residual_center_and_enclosure")


def _checkpoint_owners():
    """Price the sliced reader, not a shard mmap or full model load."""
    width, hidden, features = ckks.WIDTH, ckks.HIDDEN, ckks.FEATURES
    tokens = len(ckks.CHECKPOINT_TOKENS)
    qkv = width + 2 * features
    # Embeddings, two gamma vectors, Q/K/V plus biases, and O/gate/up/down.
    operands = 4 * (tokens * hidden + hidden + width + qkv * (hidden + 1) + 4 * width**2)
    largest_bf16_slice = 2 * width * _INTERMEDIATE_WIDTH
    if largest_bf16_slice > ckks.CHECKPOINT_READ_LIMIT:
        raise ValueError("trained K4 layer-0 BF16 slice exceeds the locked reader limit")
    return {
        "retained_fp32_slices": operands,
        # Reserve the reader maximum, plus the largest widened temporary; the
        # cropped result is covered by the complete FP32 slice allowance.
        "bounded_pread": ckks.CHECKPOINT_READ_LIMIT,
        "fp32_conversion": 2 * largest_bf16_slice,
        "embedding_concat": 4 * tokens * hidden,
        "raw_config_and_header_copies": 4 * (ckks.CHECKPOINT_CONFIG_LIMIT + ckks.CHECKPOINT_HEADER_LIMIT),
        "json_tensor_index_and_descriptor_metadata": _CHECKPOINT_METADATA,
    }


def _phase(basis, rss_owners):
    peak = basis + sum(rss_owners.values())
    margin = refresh_rss_margin(peak)
    return {
        "rss_basis_bytes": basis,
        "rss_owner_bytes": rss_owners,
        "estimated_peak_rss_bytes": peak,
        "rss_margin_bytes": margin,
        "estimated_peak_rss_with_margin_bytes": peak + margin,
    }


def _host_budget(peak_with_margin, *, extra_cache=0):
    # The verifier scans both files. Budget possible full residency through
    # replay, separately from the bounded read buffer in process RSS.
    cache = ckks.CHECKPOINT_BYTES + ckks.CHECKPOINT_CONFIG_LIMIT + extra_cache
    return {
        "file_cache_bytes": cache,
        "host_reserve_bytes": ckks.REFRESH_HOST_RESERVE,
        "launch_available_bytes": peak_with_margin + cache + ckks.REFRESH_HOST_RESERVE,
    }


def trained_k4_pin_quote():
    """Only the authenticated reader and operand digest run in this process."""
    phase = _phase(ckks.GENERATED_PLAN_RSS_BYTES, _checkpoint_owners())
    return {**phase, **_host_budget(phase["estimated_peak_rss_with_margin_bytes"])}


def trained_k4_clear_quote(*, wan=False):
    """Price through offline comparison construction without building a candidate."""
    if ckks.TWO_DECODE_SHAPES != ((4, 4), (1, 5), (1, 6)):
        raise ValueError("trained K4 phase geometry is unpriced")
    if type(wan) is not bool:
        raise ValueError("trained K4 WAN selection requires a boolean")
    preparation = upstream._delayed_preparation_quote(wan=wan, rms_rescale=4)
    checkpoint_owners = _checkpoint_owners()
    staging = ckks.TRAINED_STAGING_ALLOWANCE
    if sum(checkpoint_owners.values()) > staging:
        raise ValueError("trained K4 checkpoint owners exceed the trained staging allowance")

    fixture_bytes = upstream._DESCRIPTOR_K4_FIXTURE_BYTES
    # The split rebinds one FP32 snapshot and hashes one tensor at a time.
    # Existing operand staging covers both the snapshot and largest Q matrix.
    split_workspace = checkpoint_owners["retained_fp32_slices"] + 4 * ckks.WIDTH * ckks.HIDDEN
    if (split_workspace > preparation["operand_staging_bytes"]
            or fixture_bytes != upstream._CLIENT_PIN[0]):
        raise ValueError("trained K4 descriptor split exceeds the reviewed staging geometry")
    clear_growth = upstream._DESCRIPTOR_K4_CLEAR_BYTES - upstream._RESCALED_RMS_CLEAR_BYTES
    provider_growth = upstream._DESCRIPTOR_K4_PROVIDER_BYTES - upstream._RESCALED_RMS_PROVIDER_PIN[0]
    comparison = upstream._delayed_comparison_buffers()
    retained = {key: comparison[key] for key in _RETAINED_COMPARISON}
    # _prepare_k4_comparison returns an immutable fixture and private ideal/
    # delayed references. Downstream may hold only
    # these owners, the disk plan, and bounded binding/report metadata.
    handoff = {
        "client_fixture": fixture_bytes,
        **retained,
        "binding_and_report": _HANDOFF_REPORT_WORKSPACE,
    }
    phases = {
        "checkpoint": _phase(ckks.GENERATED_PLAN_RSS_BYTES, checkpoint_owners),
        "preparation": _phase(preparation["memory"]["rss_basis_bytes"], {
            "generated_encoding_split_and_replay": preparation["memory"]["payload_allowance_bytes"],
            "trained_slice_and_snapshot_allowance": staging,
            # Ordinary and delayed replays overlap their references; descriptor
            # replay adds semantic-cut/tail interval and coefficient screening.
            "descriptor_semantic_cut_and_replay_allowance": _DESCRIPTOR_REPLAY_WORKSPACE,
            "descriptor_manifest_growth_two_clear_one_provider": 2 * clear_growth + provider_growth,
            "binding_and_report": handoff["binding_and_report"],
        }),
        "handoff": _phase(ckks.GENERATED_PLAN_RSS_BYTES, {
            **handoff,
            "trained_staging_allocator_retention": staging,
        }),
    }
    peak = max(p["estimated_peak_rss_with_margin_bytes"] for p in phases.values())
    return {
        "scope": "trained layer-0 K4 PRE64 4/1/1 offline clear replay",
        "checkpoint_revision": ckks.CHECKPOINT_REVISION,
        "rows_and_prefixes": ckks.TWO_DECODE_SHAPES,
        "phases": phases,
        "estimated_peak_rss_bytes": max(p["estimated_peak_rss_bytes"] for p in phases.values()),
        "estimated_peak_rss_with_margin_bytes": peak,
        **_host_budget(peak),
    }


def trained_k4_serial_prequote():
    """Price local supervision before materializing the generated candidate."""
    generated = upstream._k4_delayed_memory_prequote(wan=False)
    # The generated payload includes file cache. Move it out of RSS before
    # adding the trained owners and margin. Check against the sealed quote
    # before opening scratch or checkpoint files.
    _, spools = upstream._delayed_spool_layout()
    ciphertext_cache = sum(spools.values())
    plan_growth = 4 * (upstream._DESCRIPTOR_K4_CLEAR_BYTES - upstream._RESCALED_RMS_CLEAR_BYTES)
    rss = (generated["rss_basis_bytes"] + generated["payload_allowance_bytes"] - ciphertext_cache
           + plan_growth + ckks.TRAINED_STAGING_ALLOWANCE + _HANDOFF_REPORT_WORKSPACE
           + _TRAINED_Q54_LAUNCH_PIPE_BYTES + _POST_GAMMA_BYTES)
    keys = (len(ckks.ROTATION_KEYS) + 1) * 4 * (upstream.Q + upstream.P) * _MIB
    peak = rss + refresh_rss_margin(rss)
    return {
        "estimated_peak_rss_with_margin_bytes": peak,
        **_host_budget(peak, extra_cache=upstream._DESCRIPTOR_K4_PROVIDER_BYTES + ciphertext_cache + keys),
    }


def _scratch_quote(baseline, fixture_bytes):
    keys = baseline["key_spool"]["coefficient_bytes_on_disk"]
    generated_provider = upstream._RESCALED_RMS_PROVIDER_PIN[0]
    spools = baseline["ciphertext_spools"]
    spool_peak = baseline["ciphertext_spool_live_peak"]
    phase_peak = max(max(phase["live_bytes"].values()) for phase in baseline["ciphertext_spool_phases"])
    generated_artifacts = {"keys": keys, "provider_plan": generated_provider, "client_fixture": fixture_bytes}
    if (baseline["disk_artifact_bytes"] != generated_artifacts
            or spool_peak != phase_peak
            or not max(spools.values()) <= spool_peak <= sum(spools.values())
            or baseline["disk_bytes"] != sum(generated_artifacts.values()) + spool_peak):
        raise ValueError("generated K4 scratch accounting differs")

    provider = upstream._DESCRIPTOR_K4_PROVIDER_BYTES
    floor = baseline["minimum_scratch_disk_bytes"]
    peak = keys + provider + fixture_bytes + spool_peak
    if floor != ckks.TRAINED_LIVE_SCRATCH_FLOOR or peak > floor:
        raise ValueError("trained K4 scratch estimate exceeds or differs from the reviewed scratch floor")
    return {
        "key_spool_bytes": keys,
        "provider_plan_limit_bytes": provider,
        "client_fixture_limit_bytes": fixture_bytes,
        "ciphertext_spool_peak_bytes": spool_peak,
        # The native fixture is piped; preserve the generated disk budget's
        # conservative one-fixture allowance. Clear wire is never on disk.
        "estimated_peak_bytes": peak,
        "minimum_free_bytes_after_staging": floor,
        # _check_generated_q54_disk samples the scratch descriptor after the
        # plan is staged. Budget both staged artifacts if on that filesystem.
        "minimum_free_bytes_before_staging_same_filesystem": floor + provider + fixture_bytes,
        "payload_headroom_at_scratch_floor_bytes": floor - peak,
    }


def trained_k4_admission_quote(generated_candidate, *, evaluator_threads=1, wan=False):
    """Estimate concurrent process memory and scratch for the trained K4 arm.

    Only the fixed checkpoint layout, layer 0, two Q heads/one KV group, one
    evaluator thread, fixed 4/1/1 sequence, and ordinary descriptor clear
    replay (optional RMS/QKV envelopes off) are priced. WAN is a wire-shape
    estimate only. Process RSS excludes host reserves and filesystem caches.
    This quote cannot authorize even a clear checkpoint read.
    """
    if type(evaluator_threads) is not int or evaluator_threads != 1:
        raise ValueError("trained K4 is priced only for one evaluator thread")
    phases = trained_k4_clear_quote(wan=wan)["phases"]
    if type(generated_candidate) is not upstream._Candidate:
        raise ValueError("trained delayed Q54 K4 requires the pinned generated candidate")
    baseline = upstream._generated_k4_continuation_quote(generated_candidate, wan=wan)
    comparison = baseline["client_comparison_bytes"]
    reply_staging = _q54_reply_staging(_q54_result_layout(_GENERATED_Q54_K4_PRE64_MODE)[1], 0)
    if (baseline["preparation"] != upstream._delayed_preparation_quote(wan=wan, rms_rescale=4)
            or comparison != upstream._delayed_comparison_buffers()
            or baseline["client_reply_staging_bytes"] != reply_staging
            or sum(reply_staging.values()) > baseline["common_bytes"]["client_slot_workspace"]
            or baseline["memory"] != upstream._k4_delayed_memory_prequote(wan=wan)):
        raise ValueError("generated delayed Q54 K4 sizing differs from the reviewed baseline")
    live = baseline["memory"]
    # Generated admission includes possible file cache in its payload budget.
    # Native key owners and reply buffers still count in process memory.
    live_owners = baseline["allowance_bytes"].copy()
    ciphertext_cache = live_owners.pop("ciphertext_spool_cache")
    if (sum(live_owners.values()) + ciphertext_cache != live["payload_allowance_bytes"]
            or ciphertext_cache != sum(baseline["ciphertext_spools"].values())
            or live_owners["delayed_comparison_workspace"] != sum(comparison.values())):
        raise ValueError("generated K4 spool and payload accounting differ")
    # Preserve the generated quote's conservative full-clear budget for each
    # parent, read, stream and decoded copy, using the descriptor wire size.
    copies = baseline["plan_copy_bytes"]
    if (sum(copies.values()) != live_owners["plan_copies"]
            or set(copies.values()) != {upstream._RESCALED_RMS_CLEAR_BYTES}):
        raise ValueError("generated K4 plan copy accounting differs")
    live_owners["plan_copies"] = len(copies) * upstream._DESCRIPTOR_K4_CLEAR_BYTES
    handoff = phases["handoff"]["rss_owner_bytes"].copy()
    staging = handoff.pop("trained_staging_allocator_retention")
    # Only serial assessment retains the bound post-attention gamma. The
    # active-row replay runs separately in the phase assessment workspace.
    handoff["post_gamma"] = _POST_GAMMA_BYTES
    phases["handoff"] = _phase(phases["handoff"]["rss_basis_bytes"], {
        **handoff, "trained_staging_allocator_retention": staging,
    })
    phases["live_through_assessment"] = _phase(live["rss_basis_bytes"], {
        # Includes plan/fixture copies, concurrent roles, all replies, pipe
        # and slot staging, private references, assessment and diagnostics.
        **live_owners,
        "private_launch_pipes": _TRAINED_Q54_LAUNCH_PIPE_BYTES,
        "post_gamma": _POST_GAMMA_BYTES,
        "trained_staging_allocator_retention": staging,
        "binding_and_report": handoff["binding_and_report"],
    })
    peak = max(phases.values(), key=lambda phase: phase["estimated_peak_rss_bytes"])
    # Full key residency is the admission estimate. Cache hints are not a bound.
    extra_cache = (upstream._DESCRIPTOR_K4_PROVIDER_BYTES + ciphertext_cache
                   + baseline["key_spool"]["coefficient_bytes_on_disk"])
    return {
        "scope": "trained layer-0 K4 PRE64 4/1/1 planning estimate only",
        "admission_eligible": False,
        "checkpoint_revision": ckks.CHECKPOINT_REVISION,
        "checkpoint_token_ids": ckks.CHECKPOINT_TOKENS,
        "rows_and_prefixes": ckks.TWO_DECODE_SHAPES,
        "evaluator_threads": evaluator_threads,
        "rms_rescale": 4,
        "wan": wan,
        "phases": phases,
        "retained_handoff_bytes": handoff,
        "comparison_bytes_already_in_live_payload": comparison,
        "reply_staging_bytes_already_in_live_basis": reply_staging,
        "estimated_peak_rss_bytes": peak["estimated_peak_rss_bytes"],
        "estimated_peak_rss_with_margin_bytes": peak["estimated_peak_rss_with_margin_bytes"],
        **_host_budget(peak["estimated_peak_rss_with_margin_bytes"], extra_cache=extra_cache),
        "scratch": _scratch_quote(baseline, handoff["client_fixture"]),
        # Cache can outlive descriptors or subprocesses. Key-cache estimates
        # give alternatives for verified Darwin cache hints and full residency.
        "host_file_cache_outside_process_rss_bytes": {
            "checkpoint_shard_and_config": ckks.CHECKPOINT_BYTES + ckks.CHECKPOINT_CONFIG_LIMIT,
            "staged_provider_plan": upstream._DESCRIPTOR_K4_PROVIDER_BYTES,
            "ciphertext_spools": ciphertext_cache,
            "key_spool_with_darwin_cache_hints": ckks.KEY_SPOOL_CACHE_ALLOWANCE,
            "key_spool_if_fully_cached": baseline["key_spool"]["coefficient_bytes_on_disk"],
        },
        "transport": {
            **baseline["transport"],
            "wan_estimate_requested": wan,
            "measured": False,
            "excluded": ("checkpoint reads", "local plan and fixture", "local decoded result", "protocol changes"),
        },
        "blockers": (
            "Supply an independently authenticated operand digest for the supervised checkpoint replay.",
            "Qualify descriptor replay allocation/metadata high-water and prove preparation retirement; "
            "no retained clear wire, candidate, provider bytes, checkpoint handles, or operand snapshots at live launch.",
            "Verify the one-use descriptor launch with both native roles on the pinned checkpoint.",
            "Qualify trained native ownership, scratch/cache and reply custody through cleanup, and numeric/security parity.",
            "Verify exact role retirement before accepting an empty scratch directory; open unlinked spools leave no entries.",
            "Any changed framing, extra artifact copies, optional envelopes, or unverified lifetimes require repricing.",
            *baseline["unpriced"],
        ),
    }
