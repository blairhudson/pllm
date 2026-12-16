"""Read-only pricing for one layer-0 Qwen K4 PRE64 4/1/1 request on Darwin.

The generated candidate must already exist; validating its pins can materialize
the generated split. Run this calculation separately from the trained owner
tree, before opening descriptors. It does not sample resources or grant work.
"""

from examples.benchmarks import openfhe_ckks_continuation as ckks
from examples.benchmarks import openfhe_fixed_upstream as upstream
from examples.benchmarks.openfhe_refresh_roles import refresh_memory_quote


_MIB = 1 << 20
_INTERMEDIATE_WIDTH = 4864
# Python-side allowances, not measured high-water marks or allocator limits.
_CHECKPOINT_METADATA = 16 * _MIB
_DESCRIPTOR_REPLAY_WORKSPACE = 32 * _MIB
_HANDOFF_REPORT_WORKSPACE = _MIB
_SCRATCH_SLACK = 16 * _MIB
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


def _phase(policy, basis, rss_owners, cache_owners):
    memory = refresh_memory_quote(basis, sum(rss_owners.values()))
    peak = memory["estimated_peak_bytes"]
    if peak > policy.aggregate_rss_bytes:
        raise ValueError("trained K4 phase exceeds the shared sampled RSS cap")
    return {
        "rss_basis_bytes": basis,
        "rss_owner_bytes": rss_owners,
        "rss_margin_bytes": peak - basis - sum(rss_owners.values()),
        "estimated_peak_rss_bytes": peak,
        "rss_room_bytes": policy.aggregate_rss_bytes - peak,
        "availability_cache_bytes": cache_owners,
        "minimum_available_before_phase_bytes": policy.ongoing_available_bytes + peak + sum(cache_owners.values()),
    }


def trained_k4_admission_quote(generated_candidate, *, evaluator_threads=1, wan=False):
    """Return owner estimates and hard blockers for the dormant trained K4 arm.

    Only the fixed checkpoint layout, layer 0, two Q heads/one KV group, one
    evaluator thread, fixed 4/1/1 sequence, and ordinary descriptor clear
    replay (optional RMS/QKV envelopes off) are priced. WAN is a wire-shape
    estimate only. This quote cannot authorize even a clear checkpoint read.
    """
    if ckks.TWO_DECODE_SHAPES != ((4, 4), (1, 5), (1, 6)):
        raise ValueError("trained K4 phase geometry is unpriced")
    baseline = ckks.trained_delayed_q54_feasibility(
        generated_candidate, evaluator_threads=evaluator_threads, wan=wan, rms_rescale=4,
    )
    policy = baseline["trained_policy"]
    preparation, live = (baseline["phases"][phase] for phase in ("preparation", "live"))
    checkpoint_cache = {"checkpoint_shard_and_config": preparation["checkpoint_cache_bytes"]}
    checkpoint_owners = _checkpoint_owners()
    checkpoint_slack = preparation["trained_staging_bytes"] - sum(checkpoint_owners.values())
    if checkpoint_slack < 0:
        raise ValueError("trained K4 checkpoint owners exceed the trained staging allowance")

    fixture_bytes = upstream._CLIENT_PIN[0]
    provider_bytes = upstream._RESCALED_RMS_PROVIDER_PIN[0]
    clear_growth = max(0, len(upstream._RESCALED_RMS_DESCRIPTOR_CLEAR) - len(upstream._RESCALED_RMS_CLEAR))
    comparison = baseline["client_comparison_bytes"]
    retained = {key: comparison[key] for key in _RETAINED_COMPARISON}
    # _prepare_k4_comparison returns an immutable fixture and private ideal/
    # delayed references, with no launch admission. Downstream may hold only
    # these owners, the disk plan, and bounded binding/report metadata.
    handoff = {
        "client_fixture": fixture_bytes,
        **retained,
        "binding_and_report": _HANDOFF_REPORT_WORKSPACE,
    }
    staged_file_cache = {"provider_plan": provider_bytes, "client_fixture_file": fixture_bytes}
    phases = {
        "checkpoint": _phase(policy, preparation["rss_basis_bytes"], {
            **checkpoint_owners, "staging_slack": checkpoint_slack,
        }, checkpoint_cache),
        "preparation": _phase(policy, preparation["rss_basis_bytes"], {
            "generated_encoding_split_and_replay": preparation["generated_payload_bytes"],
            "trained_slice_and_snapshot_allowance": preparation["trained_staging_bytes"],
            # Ordinary and delayed replays overlap their references; descriptor
            # replay adds semantic-cut/tail interval and coefficient screening.
            "descriptor_semantic_cut_and_replay_allowance": _DESCRIPTOR_REPLAY_WORKSPACE,
            "descriptor_clear_manifest_growth_two_copies": 2 * clear_growth,
            "binding_and_report": handoff["binding_and_report"],
        }, {**checkpoint_cache, **staged_file_cache}),
        "handoff": _phase(policy, preparation["rss_basis_bytes"], {
            **handoff,
            "trained_staging_allocator_retention": preparation["trained_staging_bytes"],
        }, {**checkpoint_cache, **staged_file_cache}),
        "live_through_assessment": _phase(policy, live["rss_basis_bytes"], {
            # Already includes the four plan copies, three fixture copies,
            # concurrent role/key work, all nine raw replies, pipe/slot staging,
            # private references, per-phase assessment and diagnostics.
            "generated_live_payload": live["generated_payload_bytes"],
            "trained_staging_allocator_retention": live["trained_staging_bytes"],
            "binding_and_report": handoff["binding_and_report"],
        }, {
            **checkpoint_cache,
            **staged_file_cache,
            # F_NOCACHE is requested by the generated native spool. Do not
            # credit the 64 MiB alternative before trained custody/cache review.
            "full_key_spool": baseline["full_key_spool_cache_bytes"],
        }),
    }
    # Existing estimate assumes the generated raw KV/residual/reply close
    # order. Retain its more conservative clear-size substitution, even
    # though no clear plan should be written. Slack is not a filesystem bound.
    scratch = baseline["generated_scratch_reference_bytes"] + clear_growth + _SCRATCH_SLACK
    launch = max(policy.launch_available_bytes,
                 *(phase["minimum_available_before_phase_bytes"] for phase in phases.values()))
    return {
        "scope": "trained layer-0 K4 PRE64 4/1/1 planning estimate only",
        "admission_eligible": False,
        "checkpoint_revision": ckks.CHECKPOINT_REVISION,
        "checkpoint_token_ids": ckks.CHECKPOINT_TOKENS,
        "rows_and_prefixes": ckks.TWO_DECODE_SHAPES,
        "evaluator_threads": evaluator_threads,
        "trained_policy": policy,
        "required_pressure": baseline["required_pressure"],
        "phases": phases,
        "retained_handoff_bytes": handoff,
        "comparison_bytes_already_in_live_payload": comparison,
        "reply_staging_bytes_already_in_live_basis": baseline["client_reply_staging_bytes"],
        "minimum_launch_availability_bytes": launch,
        "launch_shortfall_at_policy_floor_bytes": launch - policy.launch_available_bytes,
        "scratch": {
            "key_spool_bytes": baseline["full_key_spool_cache_bytes"],
            "provider_plan_limit_bytes": provider_bytes,
            "client_fixture_limit_bytes": fixture_bytes,
            "generated_staged_peak_bytes": baseline["generated_staged_disk_bytes"],
            "generated_conservative_peak_bytes": baseline["generated_scratch_reference_bytes"],
            "descriptor_clear_manifest_growth_bytes": clear_growth,
            "filesystem_slack_allowance_bytes": _SCRATCH_SLACK,
            "conservative_needed_bytes": scratch,
            "minimum_free_bytes": max(baseline["minimum_scratch_bytes"], scratch),
        },
        "transport": {
            **baseline["transport"],
            "wan_estimate_requested": wan,
            "measured": False,
            "excluded": ("checkpoint reads", "local plan and fixture", "local decoded result", "protocol changes"),
        },
        "blockers": (
            "Bind the supervised descriptor source, operand digest, and independent skip before clear replay.",
            "Qualify descriptor replay allocation/metadata high-water and prove preparation retirement; "
            "no retained clear wire, candidate, provider bytes, checkpoint handles, or operand snapshots at live launch.",
            "Bind the trained provider/fixture byte limits and role identity without using generated pins as provenance.",
            "Qualify trained native ownership, scratch/cache and reply custody through cleanup, and numeric/security parity.",
            "Any changed framing, extra artifact copies, optional envelopes, or unverified lifetimes require repricing.",
            *baseline["unpriced"],
        ),
    }
