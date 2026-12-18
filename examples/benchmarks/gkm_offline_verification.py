"""Local seeded exact-width GKM: fresh admission before a fixed-shape input.

Run: uv run --no-sync python -m examples.benchmarks.gkm_offline_verification

The same native client, two native worker owners, packed frames, decoder and
completion gate run in each arm. In-process delivery replaces HTTP. A window
larger than one uses distinct native worker owners; the deployed HTTP worker
has one active slot. This probe does not add an inventory or change verification.

The compiler transport binds source, publication and exact request geometry at
admission. Core batch-wire execution still expands worker one's seed only
after a bound claim; core window acceptance draws its row challenges after
both replies are fixed and draws terminal challenges after all claims.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import psutil

from pllm import _native
from pllm.runtime.delegated_decoder import _execute_verified_window
from pllm.runtime.delegated_protocol import PACKED_BATCH_EXECUTION, batch_contract
from pllm.runtime.delegated_transport import _NativeExchange


ROWS, OUTPUTS = 4, 2
WINDOWS = (1, 2, 4)
# Existing Rust packed-wire fault test: aggregate header + first row header.
FIRST_PACKED_WORD = 340 + 8


@dataclass(frozen=True)
class Fixture:
    args: tuple
    runtime: dict
    tensors: dict[str, bytes]

    def import_source(self, stack):
        importer = _native._GkmTransportImport(*self.args)
        stack.callback(importer.abort)
        for name, data in self.tensors.items():
            for offset in range(0, len(data), 64 << 10):
                importer.push(name, offset, data[offset:offset + (64 << 10)])
        return importer


def make_fixture(*, rows=ROWS, outputs=OUTPUTS, width=32):
    config = {
        "model_type": "qwen2", "hidden_size": width, "intermediate_size": 2 * width,
        "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1,
        "vocab_size": 64, "max_position_embeddings": 32, "hidden_act": "silu",
        "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "tie_word_embeddings": True,
    }
    linear = {"sharing": "seeded", "generation": "fixed_length_greedy",
              "execution": PACKED_BATCH_EXECUTION, "capacity": "decoder"}
    experiment = {
        "schema": "pllm.experiment.v2", "name": "gkm-offline-verification",
        "pipeline": {"model": {"source": "synthetic", "kind": "safetensors"}, "components": {
            "kernels": {"component": "pllm/cpu", "params": {"threads": 1}},
            "linear": {"component": "pllm/open-weight-verifiable-outsourcing/v1", "params": linear},
            "topology": {"component": "pllm/two-online-delegation-workers/v1", "params": {}},
            "state": {"component": "pllm/client-local-kv", "params": {}},
            "verification": {"component": "pllm/published-linear-verify/v1",
                             "params": {"acceptance": "request"}},
        }},
        "deployment": {"kind": "local", "root": "./target/gkm-offline-verification"},
        "budget": {"requests": 1, "max_input_tokens": rows, "max_new_tokens": outputs},
    }
    encoded = tuple(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
                    for value in (experiment, config))
    args = (*encoded, rows, outputs, "01" * 32, "02" * 32)
    runtime = json.loads(_native.gkm_runtime_contract(*args))
    rng = np.random.default_rng(5431)  # Synthetic public weights only; never seeds/challenges.
    tensors = {}
    for name, shape in sorted(runtime["decoder"]["source_shapes"].items()):
        array = rng.normal(0, 0.15, shape).astype("<f4")
        if "norm" in name:
            array += np.float32(1)
        tensors[name] = array.tobytes()
    return Fixture(args, runtime, tensors)


class LocalPeers:
    """In-process frame delivery for the actual _NativeExchange completion gate."""

    def __init__(self, batch, cancelled):
        self.batch = batch
        self.cancelled = cancelled
        self.workers = []
        self.batch_index = self.batch_exchanges = self.scalar_claims = self.calls = 0
        self.calls_known = True
        self.phase = "prefill"
        self.ns = Counter()
        self.bytes = Counter()
        self.late_fault = False
        self.completed_roles = 0

    def check(self):
        if self.cancelled():
            raise RuntimeError("GKM request cancelled")

    def batch_descriptor(self, kind, stage=None):
        item = self.batch["descriptors"][self.batch_index]
        if (item["kind"], item["stage"]) != (kind, stage):
            raise ValueError("GKM local descriptor mismatch")
        return item

    def exchange_batch(self, frames, descriptor, *, wire_lengths=None):
        self.check()
        if wire_lengths is None:
            wire_lengths = descriptor["request_bytes"], descriptor["reply_bytes"]
        outgoing, incoming = map(tuple, wire_lengths)
        if tuple(map(len, frames)) != outgoing:
            raise ValueError("GKM local request lengths differ")
        with clock(self.ns, "worker_execute"):
            replies = tuple(worker.execute(frame)
                            for worker, frame in zip(self.workers, frames, strict=True))
        if tuple(map(len, replies)) != incoming:
            raise ValueError("GKM local reply lengths differ")
        self.bytes["claim_upload"] += sum(outgoing)
        self.bytes["claim_download"] += sum(incoming)
        self.batch_index += 1
        self.batch_exchanges += 1
        self.scalar_claims += descriptor["rows"]
        self.calls += 2
        if self.late_fault and self.batch_index == len(self.batch["descriptors"]):
            if descriptor["kind"] != "linear" or not replies[1].startswith(b"PLGKMB02"):
                raise ValueError("GKM late fault requires a packed final linear reply")
            changed = bytearray(replies[1])
            changed[FIRST_PACKED_WORD] ^= 1
            return replies[0], bytes(changed)
        return replies

    def finish(self):
        receipts = []
        with clock(self.ns, "worker_finish"):
            for worker in self.workers:
                receipt = worker.finish()
                self.bytes["completion_download"] += len(receipt)
                receipts.append(json.loads(receipt))
                self.completed_roles += 1
        self.check()
        return receipts


@contextmanager
def clock(timings, label):
    start = perf_counter_ns()
    try:
        yield
    finally:
        timings[label] += perf_counter_ns() - start


class TracedClient:
    def __init__(self, client, timings):
        self.client, self.timings = client, timings

    def __getattr__(self, name):
        return getattr(self.client, name)

    def accept_batch(self, *replies):
        with clock(self.timings, "client_fix_and_accumulate"):
            return self.client.accept_batch(*replies)

    def finish(self):
        with clock(self.timings, "client_terminal_verify"):
            return self.client.finish()


class PreparedRequest:
    """Consume or burn an isolated native owner set; never retain start bytes."""

    def __init__(self, fixture, *, cancelled=lambda: False):
        self.stack = ExitStack()
        self.used = False
        self.contract = fixture.runtime["decoder"]
        self.peers = LocalPeers(batch_contract(fixture.runtime), cancelled)
        self.ns = self.peers.ns
        self.bytes = self.peers.bytes
        try:
            self.peers.check()
            with clock(self.ns, "client_source_import"):
                importer = fixture.import_source(self.stack)
            with clock(self.ns, "publish_and_issue"):
                self.client = importer.client()
                self.stack.callback(self.client.abort)
                if json.loads(self.client.contract()) != fixture.runtime:
                    raise ValueError("GKM native admission differs from fixture contract")
                publication = self.client.publication()
                pin = self.client.publication_digest()
                starts = self.client.starts()
                self.request_id = self.client.request_id()
            self.bytes["admission_artifact_upload"] = 2 * (len(publication) + len(pin)) + sum(map(len, starts))
            self.bytes["seed_payload_subset"] = len(starts[1]) - len(starts[0])
            with clock(self.ns, "worker_source_import_and_admit"):
                for role, start in enumerate(starts):
                    self.peers.check()
                    importer = fixture.import_source(self.stack)
                    worker = importer.worker(publication, pin, role, start)
                    self.stack.callback(worker.abort)
                    self.peers.workers.append(worker)
                    if worker.request_id() != self.request_id:
                        raise ValueError("GKM worker start differs from issued request")
            self.peers.check()
        except BaseException:
            self.close()
            raise

    def run(self, ids):
        if self.used:
            raise ValueError("GKM prepared request already consumed or burned")
        self.used = True
        try:
            exchange = _NativeExchange(TracedClient(self.client, self.ns), self.peers,
                                       len(self.contract["matrices"]) - 1)
            return _execute_verified_window(exchange, self.contract, ids,
                                            cancelled=self.peers.cancelled)
        finally:
            self.close()

    def close(self):
        self.used = True
        self.stack.close()


def output_state(result):
    return result.logits, result.kv, result.selected, result.executed, result.position


def measure(fixture, count, window, expected):
    """JIT control (window 0) or offline groups of up to window requests."""
    process = psutil.Process()
    rss_before = rss_sample_peak = process.memory_info().rss
    setup_ns, online_ns = [], []
    timings, payloads = Counter(), Counter()
    request_ids = set()
    for first in range(0, count, window or 1):
        size = min(window or 1, count - first)
        with ExitStack() as stack:
            group = []
            prep_begin = perf_counter_ns()
            for _ in range(size):
                request = PreparedRequest(fixture)
                stack.callback(request.close)
                group.append(request)
            prep_elapsed = perf_counter_ns() - prep_begin
            rss_sample_peak = max(rss_sample_peak, process.memory_info().rss)
            for index, request in enumerate(group, first):
                if request.request_id in request_ids:
                    raise RuntimeError("GKM request id repeated")
                request_ids.add(request.request_id)
                # Geometry is public at prep time; prompt IDs enter only here.
                start = perf_counter_ns()
                ids = tuple((index + row * 7) % fixture.runtime["decoder"]["vocabulary"]
                            for row in range(fixture.args[2]))
                result = request.run(ids)
                online_ns.append(perf_counter_ns() - start + (0 if window else prep_elapsed))
                rss_sample_peak = max(rss_sample_peak, process.memory_info().rss)
                if output_state(result) != expected[index]:
                    raise RuntimeError("GKM complete output/state differs from scalar reference")
                timings.update(request.ns)
                payloads.update(request.bytes)
            setup_ns.append(prep_elapsed)
    seed_bytes = payloads["seed_payload_subset"]
    setup_bytes = payloads["admission_artifact_upload"]
    total_bytes = sum(payloads.values()) - seed_bytes
    total_ns = sum(online_ns) + (sum(setup_ns) if window else 0)
    return {
        "window": window, "requests": count, "peak_live_request_sets": min(window or 1, count),
        "setup_group_ns": setup_ns, "online_request_ns": online_ns,
        "online_median_ns": median(online_ns), "total_service_ns": total_ns,
        "stage_ns_sum": dict(timings), "artifact_bytes_sum": dict(payloads),
        "online_artifact_bytes": total_bytes - (setup_bytes if window else 0),
        "total_artifact_bytes": total_bytes, "actual_network_bytes": 0,
        "rss_before_bytes": rss_before, "rss_boundary_sample_peak_bytes": rss_sample_peak,
    }


def main(argv=None):
    from pllm.runtime.delegated_decoder import execute_gkm_reference

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests", type=int, choices=range(4, 33, 4), default=8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    fixture = make_fixture()
    contract = fixture.runtime["decoder"]
    expected = [output_state(execute_gkm_reference(
        json.loads(fixture.args[1]), fixture.tensors,
        tuple((index + row * 7) % contract["vocabulary"] for row in range(ROWS)),
        decode_steps=OUTPUTS - 1, seeded=True,
    )) for index in range(args.requests)]
    batch = fixture.runtime["batch_execution"]
    report = {
        "scope": "LOCAL single-process sequential delivery; no HTTP/WAN; synthetic weights",
        "execution": PACKED_BATCH_EXECUTION,
        "shape": {"prompt_rows": ROWS, "outputs": OUTPUTS, "width": contract["width"],
                  "scalar_steps": contract["window_steps"], "exchanges": len(batch["descriptors"])},
        "synthetic_float32_source_bytes": sum(map(len, fixture.tensors.values())),
        "native_contract_payload_quote_per_request_bytes": {
            "client": batch["client_payload_bytes"], "each_worker": batch["worker_payload_bytes"],
        },
        "limitations": [
            "Window 0 is just-in-time serial; positive windows pre-admit serially in groups, "
            "then serve serially. Timing sums exclude idle wait, RSS reads and parity checks.",
            "Measured application artifact lengths only; no HTTP wrapper, credentials, manifests "
            "or packet headers. Seed payload is a subset of admission bytes.",
            "RSS is sampled at group-ready and request-return boundaries in one shared process; "
            "allocator reuse and transient native peaks are not isolated.",
            "Native owners bind fresh requests to exact public geometry; no reusable packed "
            "publication, post-fixation challenge preprocessing, or deployed worker inventory.",
            "Live owner sets are counted directly; capacity-level native payload quotes "
            "are contract allowances, not allocations or a replacement for host admission.",
        ],
        "arms": [measure(fixture, args.requests, window, expected) for window in (0, *WINDOWS)],
    }
    text = json.dumps(report, indent=2) + "\n"
    if args.output is not None:
        with args.output.open("x") as stream:
            stream.write(text)
    print(text, end="")


if __name__ == "__main__":
    main()
