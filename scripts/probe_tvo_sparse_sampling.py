"""Screen full-vocabulary rejection sampling with private W8 residual retrieval.

Local research only. The score oracle is the unchanged W8A8 head. This prices a
fixed PIR schedule and estimates its exhaustion under ideal softmax arithmetic;
it does not implement the SDK sampler or release a token to the decoder.

At temperature T, propose token i with mass exp(upper[i] / T). After fetching
its low weight bits, accept with probability exp((score[i] - upper[i]) / T).
Each accepted token has mass proportional to exp(score[i] / T); the sum ratio
gives the per-slot success probability. The screen prices one independent
private fetch per slot, even after accepting a token. An optional fixed-size
first batch replaces the largest upper bounds with original scores before
drawing proposals from the entire vocabulary.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import time
import zlib

import numpy as np

from pllm import _native
from pllm.runtime.quantization import dequantize_matmul


def split_weights(weights, residual_bits, group_width):
    # Sign-extend the high part through an arithmetic shift. The low part is
    # always unsigned, including for original negative weights.
    prefix = (weights >> residual_bits) << residual_bits
    tail = weights.view(np.uint8) & ((1 << residual_bits) - 1)
    rows, columns = weights.shape
    padding = (-columns) % group_width
    grouped = np.pad(tail, ((0, 0), (0, padding))).reshape(rows, -1, group_width)
    counts = np.stack([
        np.count_nonzero(grouped & (1 << bit), axis=2).astype(np.uint8)
        for bit in range(residual_bits)
    ])
    return prefix, tail, counts


def upper_dots(prefix_dots, counts, query, group_width):
    """For k set bits in a group, their dot is at most the sum of the k largest inputs."""
    padding = (-len(query)) % group_width
    grouped = np.pad(query, (0, padding)).reshape(-1, group_width)
    sorted_values = np.sort(grouped, axis=1)[:, ::-1]
    sums = np.pad(np.cumsum(sorted_values, axis=1, dtype=np.int32), ((0, 0), (1, 0)))
    upper = prefix_dots.copy()
    groups = np.arange(len(grouped))
    for bit, by_group in enumerate(counts):
        upper += (sums[groups, by_group].sum(axis=1, dtype=np.int32) << bit)
    return upper


def residual_records(tail, bits):
    planes = [
        np.packbits(tail & (1 << bit), axis=1, bitorder="little") for bit in range(bits)
    ]
    return np.concatenate(planes, axis=1)


def encoded_public_size(prefix, counts, residual_bits):
    """Measure zlib delivery of public bitplanes and counts in a known layout."""
    encoder = zlib.compressobj()
    size = 0
    for bit in range(residual_bits, 8):
        for start in range(0, len(prefix), 1024):
            block = prefix[start : start + 1024].view(np.uint8)
            plane = np.packbits(block & (1 << bit), axis=1, bitorder="little")
            size += len(encoder.compress(plane))
    size += len(encoder.compress(counts))
    return size + len(encoder.flush())


def unpack_record(record, bits, columns):
    planes = np.frombuffer(record, dtype=np.uint8).reshape(bits, -1)
    values = np.unpackbits(planes, axis=1, count=columns, bitorder="little")
    return np.bitwise_or.reduce(values << np.arange(bits, dtype=np.uint8)[:, None], axis=0)


def measure_pir(records, tail, bits):
    rows, width = records.shape
    table = records.tobytes()
    left, right = (_native.PrivatePageServer(table, width, party) for party in (0, 1))
    descriptor = left.descriptor()
    assert right.descriptor() == descriptor
    times = []
    for row in (0, rows // 2, rows - 1):
        qa, qb, decoder = _native.private_page_issue(*descriptor, row, leaf_bits=128)
        start = time.process_time()
        a, b = left.evaluate(qa), right.evaluate(qb)
        times.append(time.process_time() - start)
        record = decoder.decode(a, b)
        np.testing.assert_array_equal(unpack_record(record, bits, tail.shape[1]), tail[row])
    return {
        "query_reply_bytes_both_workers": sum(map(len, (qa, qb, a, b))),
        "worker_cpu_seconds_both_workers_median_per_slot": statistics.median(times),
        "public_residual_table_bytes_per_worker": len(table),
        "records_verified": len(times),
    }


def log_acceptance(scores, upper, temperature):
    """Log ratio of original softmax mass to proposal mass, using a common origin."""
    if not np.all(np.isfinite(upper)) or not np.all(np.isfinite(scores)) or np.any(scores > upper):
        raise ValueError("proposal fails to bound the original head")
    origin = float(upper.max())

    def log_mass(values):
        shifted = (values.astype(np.float64) - origin) / temperature
        return np.logaddexp.reduce(shifted)

    return min(0.0, float(log_mass(scores) - log_mass(upper)))


def session_budget(report):
    arms = {row["execution"]["case"]["name"]: row for row in report["results"]}
    baseline, offload = (arms[name] for name in ("prepared", "coupled-boundary"))
    if report["complete"] is not True or any(row["status"] != "completed" for row in arms.values()):
        raise ValueError("budget source must be a completed paired TVO session")

    def metric(row, key):
        return int(next(item["value"] for item in row["metrics"] if item["id"] == key))

    startup_saving = (
        metric(baseline, "network.startup_body_bytes") - metric(offload, "network.startup_body_bytes")
    )
    base, tvo = (row["execution"]["details"]["report"] for row in (baseline, offload))
    regular_overheads = []
    base_repeats, tvo_repeats = (
        row["traffic_decomposition"]["repeat_requests"] for row in (base, tvo)
    )
    for reference, candidate, response in zip(base_repeats, tvo_repeats, tvo["runs"][1:], strict=True):
        if any(row["generated_output_tokens"] != 8 for row in (reference, candidate)):
            raise ValueError("budget source requires eight generated tokens per request")
        privacy = response["privacy"]
        old_head_bytes = (
            privacy["private_boundary_head_download_bytes"] + privacy["private_boundary_head_upload_bytes"]
        )
        delta = (candidate["total_all_link_body_bytes"] - reference["total_all_link_body_bytes"])
        regular_overheads.append(delta - old_head_bytes)
    return {
        "startup_savings_bytes": startup_saving,
        "other_extra_bytes_per_request_median": int(statistics.median(regular_overheads)),
        "requests": 128,
        "output_tokens_per_request": 8,
        "session_exhaustion_target": 1e-6,
    }


def sharpen_envelope(scores, upper, indices):
    """Screen the envelope after fetching the exact scores for fixed private indices."""
    tightened = upper.copy()
    np.put_along_axis(tightened, indices, np.take_along_axis(scores, indices, axis=1), axis=1)
    return tightened


def sampling_screen(reference, upper, proposal_slots, temperatures, log_exhaustion_target):
    needed = -math.expm1(log_exhaustion_target / proposal_slots) if proposal_slots else None
    results = []
    for temperature in temperatures:
        accepts = [
            log_acceptance(score, bound, temperature) for score, bound in zip(reference, upper, strict=True)
        ]
        worst = min(accepts)
        worst_acceptance = math.exp(worst)
        required_slots = None
        if worst_acceptance == 1.0:
            required_slots = 1
        elif worst_acceptance > 0.0:
            required_slots = math.ceil(log_exhaustion_target / math.log1p(-worst_acceptance))
        results.append({
            "temperature": temperature,
            "minimum_log10_acceptance": worst / math.log(10),
            "median_log10_acceptance": statistics.median(accepts) / math.log(10),
            "cases_meeting_acceptance_target": (
                sum(value >= math.log(needed) for value in accepts) if needed is not None else 0
            ),
            "proposal_slots_needed_by_worst_observed_position": required_slots,
        })
    return {"minimum_acceptance_per_slot_for_target": needed, "sampling": results}


def screen(weights, scales, inputs, input_scales, *, budget, temperatures, cases):
    from pllm.native import MaskedGEMM

    matrix = MaskedGEMM(threads=1).compile(weights)
    raw = matrix.clear(inputs)
    reference = dequantize_matmul(raw, input_scales, scales)
    del matrix
    session_tokens = budget["requests"] * budget["output_tokens_per_request"]
    log_exhaustion_target = math.log(budget["session_exhaustion_target"] / session_tokens)
    cases_by_residue = {}
    for bits, group_width in cases:
        prefix, tail, counts = split_weights(weights, bits, group_width)
        if bits not in cases_by_residue:
            records = residual_records(tail, bits)
            cases_by_residue[bits] = measure_pir(records, tail, bits)
            del records
        pir = cases_by_residue[bits]
        del tail
        public_bytes = encoded_public_size(prefix, counts, bits)
        projector = MaskedGEMM(threads=1).compile(prefix)
        dots = projector.clear(inputs)
        del projector, prefix
        upper = np.stack([
            upper_dots(dot, counts, x, group_width) for dot, x in zip(dots, inputs, strict=True)
        ])
        if np.any(raw > upper):
            raise AssertionError("integer certificate missed a source dot")
        upper = dequantize_matmul(upper, input_scales, scales)
        # Row scales are already held by the TVO client.
        prefix_bytes = len(weights) * ((weights.shape[1] + 7) // 8) * (8 - bits)
        available = (
            budget["startup_savings_bytes"] - public_bytes
            - budget["requests"] * budget["other_extra_bytes_per_request_median"]
        )
        slot_bytes = pir["query_reply_bytes_both_workers"]
        # Require a strict traffic win. A union bound over output tokens does
        # not require exhaustion events at different positions to be independent.
        slots = max(0, (available - 1) // (slot_bytes * session_tokens))
        schedule = [count for count in (1, 4, 8, 16, 32, 64) if count < min(slots, len(weights))]
        results = [{
            "refinement_slots": 0,
            "proposal_slots": slots,
            **sampling_screen(reference, upper, slots, temperatures, log_exhaustion_target),
        }]
        if schedule:
            candidates = np.argsort(-upper, axis=1, kind="stable")[:, :schedule[-1]]
            for count in schedule:
                tightened = sharpen_envelope(reference, upper, candidates[:, :count])
                results.append({
                    "refinement_slots": count,
                    "proposal_slots": slots - count,
                    **sampling_screen(reference, tightened, slots - count, temperatures, log_exhaustion_target),
                })
        yield {
            "residual_bits": bits,
            "bound_group_width": group_width,
            "public_prefix_bytes": prefix_bytes,
            "public_bound_counts_bytes": counts.nbytes,
            "public_zlib_delivery_bytes": public_bytes,
            "max_fixed_slots_per_output_token": slots,
            "queries_checked": len(inputs),
            "pir": pir,
            "schedules": results,
        }


def main():
    from probe_head_retrieval import pinned_inputs

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--budget-report",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "docs/evidence/framework-study/boundary-session-16x8.json",
        help="completed paired TVO SDK report supplying startup and repeat-request traffic",
    )
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("--output must be a new file in an existing directory")
    budget = session_budget(json.loads(args.budget_report.read_text()))
    data, source, owner = pinned_inputs()
    del data["public_calibration"]
    report = {
        "schema": "pllm.tvo_sparse_sampling_screen.v3",
        "source": source,
        "budget": budget,
        "budget_report": args.budget_report.name,
        "limits": [
            "Local head screen using upstream float32 trajectories and original W8A8 head, not SDK responses.",
            "Proposal uses ideal full softmax; does not establish pinned NumPy finite distribution, RNG, or top-p parity.",
            "One native packed PIR slot per refinement and proposal, including dummy and duplicate slots.",
            "Refinement uses exact oracle scores to simulate a separate fixed PIR batch. Framing and WAN excluded.",
            "Startup and non-head overhead are projected from the paired SDK report's covered bodies.",
            "Both providers must already own the public source. Client peak RSS and attempt scheduling are unmeasured.",
            "Exhaustion must not trigger an observable private-dependent fallback or abort in an admitted protocol.",
        ],
        "cases": [],
    }
    cases = ((bits, width) for bits in (1, 2, 3, 4) for width in (56, 224))
    for case in screen(**data, budget=budget, temperatures=(0.5, 1.0, 2.0), cases=cases):
        report["cases"].append(case)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        best = [
            max(s["sampling"][i]["cases_meeting_acceptance_target"] for s in case["schedules"])
            for i in range(3)
        ]
        print(f"residual_bits={case['residual_bits']} group={case['bound_group_width']} "
              f"slots={case['max_fixed_slots_per_output_token']} best_pass_counts={best}", flush=True)
    del owner


if __name__ == "__main__":
    main()
