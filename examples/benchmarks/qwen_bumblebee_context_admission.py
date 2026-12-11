"""CPU-only pinned range and resource admission; no context execution."""

import ctypes
import json
import os
from pathlib import Path
import secrets
import shutil
import stat
import subprocess
from tempfile import mkdtemp

from examples.benchmarks import qwen_bumblebee_context_proof as proof
from examples.benchmarks import qwen_bumblebee_generated_context as generated
from examples.benchmarks import qwen_bumblebee_resident_qk as resident
from pllm.runtime.benchmark_resources import (
    ExecutionResourceScope, ResourcePolicyViolation, _policy_host_observation,
)


LAUNCH_BYTES = 4_819_638_888
AGGREGATE_RSS_BYTES = 8 << 30
PINS = (
    "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45",
    "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
    "4da7b571b393b322e759e7be0337fc85c4427fd4b63b1e7241825526de7acdad",
    "4ca4e34c16da5d175781d4bd8bab1af4dae14ff6f9dcef0da90d091142b5d455",
)


def _check_quote(quote, ceiling):
    subtotal, margin, reserve = (quote[name] for name in ("subtotal_bytes", "margin_bytes", "reserve_bytes"))
    components = ("base_score_subtotal_bytes", "inventory_with_copies_bytes", "frames_bytes",
                  "tensors_bytes", "metadata_bytes", "report_and_oracles_bytes",
                  "snapshot_overlap_bytes", "proof_work_bytes")
    if (quote["source_backing_bytes"] != resident.key.CHECKPOINT_BYTES
            or quote["base_score_subtotal_bytes"] != resident.resource_quote(pinned=True)["subtotal_bytes"]
            or any(quote[name] != ceiling[name] or quote[name] <= 0
                   for name in ("snapshot_overlap_bytes", "proof_work_bytes"))
            or subtotal != sum(quote[name] for name in components)
            or margin != (subtotal + 3) // 4 or reserve != generated.CONTEXT_RESERVE_BYTES
            or quote["launch_available_bytes"] != subtotal + margin + reserve
            or quote["launch_available_bytes"] > LAUNCH_BYTES):
        raise ValueError("pinned context quote differs from reviewed costs or ceiling")


def _admit(resources, read, ceiling):
    def read_reviewed():
        rows, gamma, sources, pins = read()
        if pins != PINS:
            raise ValueError("pinned context source differs from reviewed four pins")
        return rows, gamma, sources, pins

    prepared, approval = resident._prepare_approved_join(
        read_reviewed, session=secrets.token_bytes(32), request=secrets.token_bytes(32),
        resources=resources, pinned=True,
    )
    try:
        context = approval.context
        quote = approval.claim(prepared, resources)
        approval.check(prepared.composition, context)
        _check_quote(quote, ceiling)
    finally:
        approval.retire()

    try:
        approval.claim(prepared, resources)
    except ValueError:
        pass
    else:
        raise RuntimeError("retired pinned context approval was replayed")
    try:
        resident._check_issued(prepared, context=True)
    except ValueError:
        pass
    else:
        raise RuntimeError("pinned context preparation remained issued after claim")

    return {
        "status": "pinned context CPU-only admission",
        "pins": dict(zip(("publisher_config", "publisher_shard", "qk_selection", "kv_selection"), PINS, strict=True)),
        "context_sha256": context.operation("context").split(".")[0],
        "plan_sha256": prepared.composition.projection.plan.hex(),
        "public_score_certificate": proof._score_range_summary(context.score_bounds, context.score_scale),
        "pre_read_quote": ceiling,
        "exact_quote": quote,
        "approval_retired": True,
        "replay_refused": True,
    }


def _stage_report(cache_root, output):
    key = resident.key
    if (key.PUBLISHER_CONFIG_SHA256, key.PUBLISHER_SHARD_SHA256, resident.QK_SHA256, resident.KV_SHA256) != PINS:
        raise ValueError("pinned context reader pins differ from reviewed pins")
    ceiling = generated.approval_launch_quote(pinned=True)
    policy = generated.approval_policy(pinned=True)
    _check_quote(ceiling, ceiling)
    if policy.launch_available_bytes != LAUNCH_BYTES or ceiling["launch_available_bytes"] != LAUNCH_BYTES:
        raise ValueError("pinned context pre-read ceiling differs from reviewed floor")
    key._controlled_report(output, policy, lambda resources: _admit(
        resources, lambda: resident._read_joined_source(cache_root), ceiling,
    ))


def _final_peak(resources):
    """Sample after settlement, when verified retirement leaves only this PID."""
    started = resources.clock()
    try:
        resources.readings.observe(_policy_host_observation(resources.snapshot()))
        if resources.members or resources.roots or resources.controller[0] != os.getpid():
            raise ValueError("supervisor process ownership uncertain")
        rss = resources._fresh(resources.controller).memory_info().rss
        resources._fresh(resources.controller)
        if type(rss) is not int or rss < 0:
            raise ValueError("invalid supervisor RSS")
        resources._budget(started)
    except Exception as error:
        raise ResourcePolicyViolation(f"CPU admission final observation failed: {error}") from error
    peak = max(resources.peak_rss, rss)
    if peak > resources.policy.aggregate_rss_bytes:
        raise ResourcePolicyViolation("CPU admission final aggregate RSS ceiling violated")
    return peak


def _stage_publication(stream, resources):
    document = json.load(stream)
    document["packet_sampled_peak_aggregate_rss_bytes"] = "@packet-rss@"
    encoded = resources._action(resources._scopefull.records["result"],
        lambda: (json.dumps(document, sort_keys=True) + "\n").encode())
    marker = b'"@packet-rss@"'
    offset = encoded.index(marker)
    if encoded.count(marker) != 1 or stream.seek(0) != 0 or stream.write(encoded) != len(encoded):
        raise OSError("CPU admission report staging failed")
    stream.truncate()
    stream.seek(offset)
    return len(marker)


def _exclusive_rename():
    # Darwin RENAME_EXCL refuses even an existing empty directory.
    rename = ctypes.CDLL(None, use_errno=True).renamex_np
    rename.argtypes = ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint
    rename.restype = ctypes.c_int
    return rename


def publish(run_dir, worker):
    """Own staging outside the timed worker; publish only after it exits cleanly."""
    accepted = run_dir / "accepted"
    if accepted.exists() or accepted.is_symlink():
        raise FileExistsError(accepted)
    policy = generated.approval_policy(pinned=True)
    if policy.aggregate_rss_bytes != AGGREGATE_RSS_BYTES:
        raise ValueError("CPU admission aggregate RSS policy changed")
    resources = ExecutionResourceScope(policy)
    entry = resources._scopefull
    retirement = entry.records["retire"]
    stage = None
    released = False
    try:
        resources.start()
        stage = Path(mkdtemp(prefix=".private.", dir=run_dir))
        report = stage / "admission.json"
        worker(report, resources)
        resources.begin_terminal()
        entry.run(retirement)
        if set(stage.iterdir()) != {report} or not stat.S_ISREG(report.lstat().st_mode):
            raise ValueError("CPU admission staging did not retire cleanly")
        rename = _exclusive_rename()
        source, destination = os.fsencode(stage), os.fsencode(accepted)
        with report.open("r+b", buffering=0) as stream:
            width = _stage_publication(stream, resources)
            resources.finish()
            resources._success_handoff()
            released = True
            peak = f"{_final_peak(resources):{width}d}".encode()
            if stream.write(peak) != width:
                raise OSError("CPU admission RSS report staging failed")
        if rename(source, destination, 0x00000004) != 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error), accepted)
    except BaseException as error:
        # Retire the writer before removing its staging, keeping the packet
        # monitor alive through cleanup. Retry neither a wait nor a signal.
        if not released:
            entry.root(error, "cpu_admission")
            for name in ("terminal_budget", "retire"):
                entry.attempt(entry.records[name])
        try:
            if stage is not None:
                if (not retirement.action_ack or retirement.raw_error is not None
                        or retirement.capture_error is not None or retirement.bookkeeping_error is not None
                        or resources.discovery_unknown or resources.roots or resources.members):
                    raise RuntimeError(f"CPU admission writer retirement uncertain; retained staging: {stage}")
                shutil.rmtree(stage)
        except OSError as cleanup:
            raise RuntimeError(f"CPU admission staging cleanup failed: {stage}") from cleanup
        finally:
            if not released:
                entry.fail(error)
        raise


def run_timed(resources, command, timeout=600):
    process = resources.launch(subprocess.Popen, command, stdin=subprocess.PIPE)
    resources.communicate(process, b"1", timeout=timeout)
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)
