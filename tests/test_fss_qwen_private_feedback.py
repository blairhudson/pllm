"""Pinned literal Qwen qualification; use the installed wheel and local cache."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading

import pytest


def test_bf16_oracle_rounding_matches_scalar_contract():
    import numpy as np
    from examples.papers.fusefss_qwen_oracle import quantize_bf16, scalar_reference

    ref = scalar_reference()
    words = np.arange(1 << 16, dtype=np.uint16)
    # Include signed zeros, subnormals, ties and both signs; exclude values
    # outside the ring from this parity comparison.
    exponent = (words >> 7) & 255
    words = words[exponent < 164]
    expected = [ref.ieee_q12("bf16", f"{word:04x}") for word in words]
    assert quantize_bf16(words.astype("<u2").tobytes()).tolist() == expected
    with pytest.raises(ValueError, match="invalid public Q12"):
        quantize_bf16(bytes.fromhex("807f"))


@pytest.mark.slow
@pytest.mark.skipif(os.getenv("PLLM_RUN_FSS_QWEN_PRIVATE_FEEDBACK") != "1",
                    reason="opt in to full installed-wheel pinned FuseFSS 1+2")
def test_pinned_qwen_private_feedback(monkeypatch):
    import httpx
    import pllm
    from examples.papers import fusefss_qwen_minimal
    from examples.papers.fusefss_qwen_oracle import CONFIG, INPUT, TOKENIZER
    from pllm._cli.benchmark_output import write_atomic_json
    from pllm.runtime import fss_transport as transport
    from pllm.runtime.benchmark_memory import host_memory
    from pllm.runtime.fss_client import FssClient
    from pllm.runtime.servers import LocalTopology

    root = Path(__file__).resolve().parents[1]
    assert not Path(pllm.__file__).resolve().is_relative_to(root / "python")
    cache = Path(os.environ["HF_HUB_CACHE"])
    snapshot = (cache / "models--Qwen--Qwen2.5-0.5B-Instruct" / "snapshots" / fusefss_qwen_minimal.REVISION)
    assert snapshot.is_dir()
    output = Path(os.environ["PLLM_FSS_QWEN_REPORT"])
    assert output.parent.is_dir() and not output.exists()
    tape_volume = Path(tempfile.gettempdir())
    phases = {"launch": shutil.disk_usage(tape_volume).free}
    pins = {
        "checkpoint": "f69322057253c4fb853c10e73da5d84111262e0fb1edba33933b9e5b8caf59fd",
        "source_lock": "383f5ed6947ba56ceed6083a9503d6302f09559e1e57ee614409900b36084c29",
        "config": CONFIG, "tokenizer": TOKENIZER,
    }

    # Run the streaming oracle in its own lifetime, so role admission observes
    # the host after the oracle has released all checkpoint state.
    oracle_ceiling = 256 << 20
    host = host_memory()
    print(f"Launch: pressure={host.pressure}, available memory={host.available} bytes, "
          f"tape filesystem free={phases['launch']} bytes", flush=True)
    assert host.pressure == "normal" and host.available >= oracle_ceiling
    oracle = json.loads(subprocess.check_output(
        [sys.executable, "-m", "examples.papers.fusefss_qwen_oracle", str(snapshot)],
        cwd=root, timeout=120, text=True,
    ))
    assert oracle["rss_peak_bytes"] <= oracle_ceiling
    states = oracle["states"]
    first, second = (state["selected"] for state in states)
    assert [state["prefix"] for state in states] == [[INPUT], [INPUT, first]]
    print(f"Independent oracle: {oracle['seconds']:.3f}s, peak RSS {oracle['rss_peak_bytes']} bytes", flush=True)

    calls, receipts, final_checks = [], {}, []
    stop = threading.Event()
    closing = threading.Event()
    sample = {"minimum_free": shutil.disk_usage(tape_volume).free}
    post, receipt = transport._Peers._post, transport._receipt
    execute, validate, close = FssClient._execute, FssClient._validate_result, LocalTopology.close

    def execute_pinned(client, source, ids, count, attempt):
        assert dict(source.snapshot_pins) == pins
        assert tuple(ids) == (INPUT,) and count == 2
        return execute(client, source, ids, count, attempt)

    async def observe_post(peers, index, action, *args, **kwargs):
        if kwargs.get("phase") == "online" or (index == 2 and action == "finish"):
            calls.append((index, action, kwargs.get("phase")))
        return await post(peers, index, action, *args, **kwargs)

    def observe_receipt(raw, role, **kwargs):
        result = receipt(raw, role, **kwargs)
        assert role not in receipts
        receipts[role] = result[2].get("records_read", 0)
        return result

    def validate_result(client, result, source, ids, count):
        validate(client, result, source, ids, count)
        assert result.selected == (first, second)
        assert calls[:5] == [(2, "finish", "setup"), (0, "input", "online"), (1, "input", "online"),
                             (0, "start", "online"), (1, "start", "online")]
        assert sorted(calls[5:]) == [(0, "finish", "online"), (1, "finish", "online")]
        assert set(receipts) == {"dealer", "worker_a", "worker_b"}
        assert receipts == {"dealer": 0, "worker_a": 10_986_674, "worker_b": 10_986_674}
        for role, (url, key) in client.role_connections.items():
            response = httpx.get(url.removesuffix("/v1") + "/v1/fss/metrics",
                                 headers={"authorization": f"Bearer {key}"}, timeout=10, trust_env=False)
            response.raise_for_status()
            metrics = response.json()
            assert metrics["role"] == role
            assert (metrics["active_sessions"], metrics["seen_requests"], metrics["retired_sessions"]) == (0, 1, 1)
        final_checks.append(True)

    def observe_close(topology):
        phases.setdefault("close_enter", shutil.disk_usage(tape_volume).free)
        closing.set()
        try:
            return close(topology)
        finally:
            if topology.closed:
                phases["close_exit"] = shutil.disk_usage(tape_volume).free
            closing.clear()

    def sample_disk():
        while not stop.wait(0.5):
            free = shutil.disk_usage(tape_volume).free
            sample["minimum_free"] = min(sample["minimum_free"], free)
            if closing.is_set():
                sample["close_sample_minimum_free"] = min(sample.get("close_sample_minimum_free", free), free)

    monkeypatch.setattr(transport._Peers, "_post", observe_post)
    monkeypatch.setattr(transport, "_receipt", observe_receipt)
    monkeypatch.setattr(FssClient, "_execute", execute_pinned)
    monkeypatch.setattr(FssClient, "_validate_result", validate_result)
    monkeypatch.setattr(LocalTopology, "close", observe_close)
    monitor = threading.Thread(target=sample_disk)
    monitor.start()
    try:
        report = fusefss_qwen_minimal.benchmark(private_feedback=True, timeout=5400)
    finally:
        stop.set()
        monitor.join()
        print(f"FuseFSS tape filesystem available bytes: {phases | sample}", flush=True)

    assert final_checks == [True]
    assert phases.keys() == {"launch", "close_enter", "close_exit"}
    assert report["checks"]["passed"]
    assert report["runtime_contract"]["completed_program_geometry"] == {"input_tokens": 1, "output_tokens": 2}
    assert report["runtime_contract"]["kv_reuse"] is False
    retirement = report["owned_provider_retirement"]
    assert retirement["observation_complete"] is True and retirement["topology_close_outcome"] == "completed"
    assert {role for owner in retirement["owners"] for role in owner["roles"]} == set(receipts)
    assert all(owner["state"] == "retired" for owner in retirement["owners"])
    report["pinned_literal_qualification"] = {
        "selection_prefix_rows": [1, 2], "exact_final_ids_matched": True,
        "oracle_peak_rss_bytes": oracle["rss_peak_bytes"], "oracle_seconds": oracle["seconds"],
        "oracle_logits_sha256": [state["logits_sha256"] for state in states],
        "retired_sessions": {role: 1 for role in receipts}, "tape_records_consumed": receipts,
        "tape_filesystem_free_bytes": phases | sample,
        "launch_host": {"pressure": host.pressure, "available_memory_bytes": host.available},
    }
    write_atomic_json(output, report, replace=False)
