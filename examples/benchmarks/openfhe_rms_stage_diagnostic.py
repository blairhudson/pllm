"""Isolated, generated OpenFHE RMS terminal diagnostics and clear references."""

import argparse
from hashlib import blake2b, sha256
import json
from math import fsum
import os
from pathlib import Path
from struct import unpack_from
from time import monotonic, perf_counter

import numpy as np

from examples.benchmarks.openfhe_ckks_continuation import (
    CONTINUATION_LAUNCH_FLOOR, KEY_SPOOL_CACHE_ALLOWANCE, _encode_report, _schedule_quote, supervise_ckks_control,
)
from examples.benchmarks.openfhe_identity_floor_42 import error_components
from examples.benchmarks.openfhe_packed_schedule import PackedSchedule
from examples.benchmarks.openfhe_post_mlp_42 import (
    RMS_TOWERS, ROWS, SLOTS, STRIDE, TERMINAL_TOWERS, TIMEOUT, TRAINED_POST_RMS, WIDTH,
    fixture, resource_quote as composed_quote,
)
from examples.benchmarks.openfhe_refresh_roles import refresh_memory_quote, run_roles


FIXTURE_SHA256 = "5ec6dd9bd87ae48eb12b79437d0fa5814f30957e78be5de7fd7f6d9a0da5705f"
PLAN_SHA256 = "b3ef1df2044a05d10a8cd7fba8abbbcb38026d20ccb1e2eaab94aa394e67edbb"
# One-based result IDs in each serialized RMS program, after the normal rescale.
STAGES = {"square": (5, 19), "reduced": (21, 19), "pre_mask": (113, 11), "masked": (114, 10)}
COMPARISONS = {
    "square-sum": ("square", "reduced"),
    "gamma-mask": ("pre_mask", "masked"),
    "reduction": ("reduced",),
    "reduction-order": ("reduced",),
    "reduction-gain": ("reduced",),
}
REDUCTION_GAIN = 128
REDUCTION_OPERAND_DIGESTS = (
    "de8b9a126fab082a7e0c3526fb8e125e4b9ce15f91ac4d477b63cde48df6fed8",
    "7c4548278bc219f56cdc08fe46cb54361ba84e39356f3cda24520908a6cd7329",
)
REDUCTION_ORDER_DIGESTS = {
    "forward": "c2d280f9da65cb240ff36f7a2415bdd771e730ecaf89b686128bf9bd766ec217",
    "reverse": "4e1b6039eec7874ac5316f2e5d21e710c20086c600854040dab5b356b8130b1d",
}
REDUCTION_GAIN_PREFIXES = {
    "gain-baseline": (None, 1, "5e441e07c5ad688ee438d44277336751ab2b5e7bc9d347489a2113aa464b8da7"),
    "gain-pre": (5, 16, "5cbee70de3ede69ec74a43a8239a329a2d607a2c1849f30dd0ede8944c68abd6"),
    "gain-post": (21, 16, "007fc565b29f1ff0a385b2176be3500ed854deb405365cc8bf560f5441ad3926"),
}
GAIN_RESIDUAL_DIGESTS = (
    "9e3875b2767966f5d98ed508b6fd94a025d5022a9c1816205c3ceeca83d2fde7",
    "80b5d12228c3f16a9c068f30ab5451f730a533a8b86cef4b36f890eae775f0fc",
)


def _clear_stages(data, plan):
    if sha256(data).hexdigest() != FIXTURE_SHA256 or sha256(plan).hexdigest() != PLAN_SHA256:
        raise ValueError("not the reviewed generated RMS fixture and plan")
    offset = 0
    stages = []
    gamma = []
    for residual in np.frombuffer(data, dtype="<f8").reshape(2, SLOTS):
        count, = unpack_from("<H", plan, offset)
        offset += 2
        values = [residual]
        for record in range(1, count + 1):
            op, left, rhs = unpack_from("<HHH", plan, offset)
            offset += 6
            source = values[left]
            if op in (2, 3, 6):
                size = 1 if op == 2 else SLOTS
                coefficients = np.frombuffer(plan, dtype="<f8", count=size, offset=offset)
                offset += size * 8
                value = source * coefficients if op == 3 else source + coefficients
                if record == STAGES["masked"][0]:
                    gamma.append(coefficients)
            elif op == 0:
                value = source + values[rhs]
            elif op == 1:
                value = source * values[rhs]
            elif op == 4:
                value = -source
            elif op == 5:
                value = np.roll(source, -rhs)
            else:
                raise ValueError("unknown packed RMS operation")
            values.append(value)
        stages.append([values[record] for record, _ in STAGES.values()])
    return np.asarray(stages), np.asarray(gamma)


def _summarize(actual, reference, gamma, ideal):
    if actual.shape != reference.shape or not np.isfinite(actual).all():
        raise ValueError("expected finite two-phase generated RMS stage observations")
    results = []
    for observed, clear, mask, oracle in zip(actual, reference, gamma, ideal, strict=True):
        square, reduced, pre_mask, masked = observed
        # The 128-feature binary-tree reduction sums every feature once per
        # lane. Use an independent sum of decoded squares, not a second copy
        # of the evaluator's rotate/add sequence.
        square_sum = np.sum(square.reshape(WIDTH, STRIDE), axis=0)
        return_to_rms_units = pre_mask * mask
        results.append({
            **{name: error_components(value, expected) for name, value, expected
               in zip(STAGES, observed, clear, strict=True)},
            "reduction_vs_decoded_square_sum": error_components(reduced, np.tile(square_sum, WIDTH)),
            "reduction_active_row_spread": np.ptp(reduced.reshape(WIDTH, STRIDE)[:, :ROWS], axis=0).tolist(),
            **_reduction_geometry(reduced),
            "mask_vs_decoded_pre_mask": error_components(masked, return_to_rms_units),
            "masked_vs_ideal_rms": error_components(masked, oracle),
        })
    return results


def clear_report():
    data, plan, expected, _ = fixture()
    reference, gamma = _clear_stages(data, plan)
    # Independently check square, energy broadcast and final gamma geometry.
    scaled = TRAINED_POST_RMS.gain * np.frombuffer(data, dtype="<f8").reshape(2, WIDTH, STRIDE)
    square = scaled**2
    np.testing.assert_array_equal(reference[:, 0], square.reshape(2, SLOTS))
    np.testing.assert_allclose(reference[:, 1].reshape(2, WIDTH, STRIDE),
                               np.broadcast_to(square.sum(axis=1, keepdims=True), square.shape),
                               rtol=1e-14, atol=0)
    np.testing.assert_array_equal(reference[:, 2] * gamma, reference[:, 3])
    return {
        "scope": "clear generated references; no native observations",
        "fixture_sha256": FIXTURE_SHA256,
        "plan_sha256": PLAN_SHA256,
        "stage_record_and_towers": STAGES,
        "phases": _summarize(reference, reference, gamma, expected[:, 0]),
    }


def _full_slot_errors(actual, reference):
    difference = actual - reference
    return {
        "checked_slots": difference.size,
        "max_abs": float(np.max(np.abs(difference))),
        "rms": float(np.sqrt(np.mean(difference**2))),
        **error_components(actual, reference),
    }


def _reduction_geometry(slots):
    features = slots.reshape(WIDTH, STRIDE)
    half = WIDTH // 2
    contrast = features[:half] - features[half:]
    return {
        "across_feature_spread_per_lane": np.ptp(features, axis=0).tolist(),
        "opposite_feature_contrast": {
            "checked_pairs": contrast.size,
            "max_abs": float(np.max(np.abs(contrast))),
            "rms": float(np.sqrt(np.mean(contrast**2))),
        },
    }


def _reduction_operand(clear, phase):
    operand = (clear / REDUCTION_GAIN).astype("<f8").tobytes()
    if blake2b(operand, digest_size=32).hexdigest() != REDUCTION_OPERAND_DIGESTS[phase]:
        raise ValueError("not the pinned generated RMS reduction operand")
    return operand


def _lane_errors(actual, clear):
    error = (actual - clear).reshape(WIDTH, STRIDE)
    return {
        name: {"checked_slots": part.size, "max_abs": float(np.max(np.abs(part))),
               "rms": float(np.sqrt(np.mean(part**2)))}
        for name, part in (("active", error[:, :ROWS]), ("padding", error[:, ROWS:]))
    }


def _gain_reference(data, phase):
    operand = data[phase * SLOTS * 8 : (phase + 1) * SLOTS * 8]
    residual = np.frombuffer(operand, dtype="<f8").reshape(WIDTH, STRIDE)
    if (blake2b(operand, digest_size=32).hexdigest() != GAIN_RESIDUAL_DIGESTS[phase]
            or not np.all(np.abs(residual) <= 1 / 16) or np.any(residual[:, ROWS:])):
        raise ValueError("not the bounded generated RMS gain operand")
    return np.tile([fsum((TRAINED_POST_RMS.gain * float(x)) ** 2 for x in lane)
                    for lane in residual.T], WIDTH)


def _gain_prefix_quotes(plan, phase):
    # The first 21 records of the admitted phase contain no coefficient payloads.
    offset = 0
    if phase == 1:
        count, = unpack_from("<H", plan, offset)
        offset += 2
        for _ in range(count):
            op, = unpack_from("<H", plan, offset)
            offset += 6 + {2: 8, 3: SLOTS * 8, 6: SLOTS * 8}.get(op, 0)
    quotes = {}
    for arm, (insert_after, normalizer, digest) in REDUCTION_GAIN_PREFIXES.items():
        packed = PackedSchedule(SLOTS, 20, unary=True)
        mapped = [0]
        for record in range(1, 22):
            op, left, rhs = unpack_from("<HHH", plan, offset + 2 + 6 * (record - 1))
            if op == 5:
                result = packed.rotate(mapped[left], rhs)
            elif op == 1:
                result = packed.multiply(mapped[left], mapped[rhs])
            elif op == 0:
                result = packed.add(mapped[left], mapped[rhs])
            else:
                raise ValueError("unexpected generated RMS gain operation")
            if record == insert_after:
                for _ in range(4):
                    result = packed.add(result, result)
            mapped.append(result)
        encoded = packed.encode(result, output_towers=19)
        quote = _schedule_quote(packed, result)
        if blake2b(encoded, digest_size=32).hexdigest() != digest or quote["live_towers"] != 57:
            raise ValueError("generated RMS executable prefix digest or liveness mismatch")
        quotes[arm] = {**quote, "executable_prefix_blake2b256": digest, "normalizer": normalizer}
    return quotes


def _gain_metrics(actual, clear):
    return {**_full_slot_errors(actual, clear), **_reduction_geometry(actual),
            "errors_by_lane_region": _lane_errors(actual, clear)}


def _compare(comparison, observed, clear, gamma):
    upstream, downstream = observed
    if comparison == "square-sum":
        propagated = np.tile(upstream.reshape(WIDTH, STRIDE).sum(axis=0), WIDTH)
    else:
        propagated = upstream * gamma
    result = {
        "downstream_vs_propagated_decoded_upstream": _full_slot_errors(downstream, propagated),
        "propagated_decoded_upstream_vs_clear_downstream": _full_slot_errors(propagated, clear[1]),
    }
    if comparison == "square-sum":
        result["downstream_across_feature_spread_per_lane"] = np.ptp(
            downstream.reshape(WIDTH, STRIDE), axis=0,
        ).tolist()
    else:
        result["downstream_max_abs_where_gamma_mask_is_zero"] = float(np.max(np.abs(downstream[gamma == 0])))
    return result


def resource_quote(data, plan, schedule):
    base = composed_quote(data, plan, schedule)
    phases = dict(base["phase_basis_bytes"])
    # Both roles can hold the same terminal: two ciphertexts at 2 MiB/tower.
    reply_pair = 4 * max(towers for _, towers in STAGES.values()) << 20
    phases["reply_after_keys_retire"] += reply_pair - (4 * (RMS_TOWERS + TERMINAL_TOWERS) << 20)
    # Retain the full five-rotation + relin key schedule for the rotation arm.
    # Its 19-tower suffix holds at most three live ciphertexts; the keyless
    # doubling arm holds at most two. Each pair retires before the next starts.
    # Charge the immutable evaluator snapshot + stream copy separately and
    # bound the clear references, operands and decoded buffers by another MiB.
    extra = 2 * len(plan) + (1 << 20)
    quote = refresh_memory_quote(base["common_basis_bytes"] + max(phases.values()),
                                 base["payload_allowance_bytes"] + extra)
    quote["launch_available_bytes"] = max(
        CONTINUATION_LAUNCH_FLOOR, quote["launch_available_bytes"] + KEY_SPOOL_CACHE_ALLOWANCE,
    )
    return {
        **quote, "status": "provisional serial generated RMS terminal estimate",
        "phase_basis_bytes": phases,
        "terminal_reply_pair_bytes": reply_pair,
        "additional_snapshot_and_clear_buffer_bytes": extra,
        "minimum_scratch_disk_bytes": base["minimum_scratch_disk_bytes"],
    }


def live(probe, comparison, phase, replicate, *, deadline=None):
    from pllm.runtime.benchmark_resources import _POLICY_CLEANUP_SECONDS

    if deadline is None:
        deadline = monotonic() + TIMEOUT
    # A timed-out role must leave time for the existing bounded retirement
    # episode. Resource supervision and report staging share the full deadline.
    work_deadline = deadline - _POLICY_CLEANUP_SECONDS
    stages = COMPARISONS[comparison]
    if phase not in (0, 1) or replicate not in (0, 1):
        raise ValueError("generated RMS phase and replicate must each be 0 or 1")
    data, plan, expected, schedule = fixture()
    reference, gamma = _clear_stages(data, plan)
    clear = [reference[phase, tuple(STAGES).index(stage)] for stage in stages]
    ordered = comparison == "reduction-order"
    gain_test = comparison == "reduction-gain"
    matched = ordered or comparison == "reduction"
    operand = _reduction_operand(clear[0], phase) if matched else None
    quote = resource_quote(data, plan, schedule)
    if gain_test:
        clear = [_gain_reference(data, phase)]
        gain_quotes = _gain_prefix_quotes(plan, phase)
        # Prefix peaks are below the existing full-plan budget; all three
        # keyed pairs retire serially. No extra spool or ciphertext is held.
        quote["gain_arms"] = {
            arm: {**prefix, "estimated_peak_bytes": quote["estimated_peak_bytes"],
                  "minimum_scratch_disk_bytes": quote["minimum_scratch_disk_bytes"],
                  "input_ciphertext_coefficient_bytes": 40 << 20,
                  "terminal_reply_pair_bytes": quote["terminal_reply_pair_bytes"]}
            for arm, prefix in gain_quotes.items()
        }

    def measure(resources):
        resources.remaining(work_deadline)
        scratch_fd = os.open(os.environ.get("TMPDIR", "/tmp"), os.O_RDONLY | os.O_DIRECTORY)
        try:
            return measure_stages(resources, scratch_fd)
        finally:
            os.close(scratch_fd)

    def check_scratch(scratch_fd):
        scratch = os.fstatvfs(scratch_fd)
        if scratch.f_bavail * scratch.f_frsize < quote["minimum_scratch_disk_bytes"]:
            raise ValueError("insufficient temporary disk space for generated RMS evaluation keys")

    def measure_stages(resources, scratch_fd):
        observed, reports = [], {}
        for stage, reference_slots in zip(stages, clear, strict=True):
            record, towers = STAGES[stage]
            stage_report = {"record": record, "towers": towers, "level": 54 - towers, "degree": 1}
            if gain_test:
                arms = REDUCTION_GAIN_PREFIXES
            elif ordered:
                arms = (*REDUCTION_ORDER_DIGESTS, "identity")
            else:
                arms = ("rotate", "double", "identity") if matched else ("eval", "identity")
            for arm in arms:
                if gain_test or arm in ("eval", "rotate", *REDUCTION_ORDER_DIGESTS):
                    resources.remaining(work_deadline)
                    check_scratch(scratch_fd)
                payload = data
                if arm == "identity":
                    payload += reference_slots.astype("<f8").tobytes()
                elif matched:
                    payload += operand
                resources.remaining(work_deadline)
                started = perf_counter()
                output = run_roles(
                    probe, payload, packed_plan=plan, resources=resources, rms_stage_42=(arm, phase, record),
                    rms_scratch_fd=scratch_fd, continuation_evaluator_threads=1, deadline=work_deadline,
                )
                resources.remaining(work_deadline)
                actual = np.frombuffer(output, dtype="<f8")
                if actual.shape != (SLOTS,) or not np.isfinite(actual).all():
                    raise ValueError("expected one finite full-slot generated RMS terminal")
                elapsed = perf_counter() - started
                if gain_test:
                    normalizer = gain_quotes[arm]["normalizer"]
                    stage_report[arm] = {
                        **gain_quotes[arm],
                        "raw": _gain_metrics(actual, reference_slots * normalizer),
                        "unscaled": _gain_metrics(actual / normalizer, reference_slots),
                        "role_launch_through_both_joins_seconds": elapsed,
                    }
                    continue
                stage_report[arm] = {
                    **_full_slot_errors(actual, reference_slots),
                    **(_reduction_geometry(actual) if record == 21 else {}),
                    "role_launch_through_both_joins_seconds": elapsed,
                }
                if ordered:
                    stage_report[arm]["errors_by_lane_region"] = _lane_errors(actual, reference_slots)
                if arm == "eval":
                    observed.append(actual)
            reports[stage] = stage_report
        if gain_test:
            comparison_report = {
                "operand_blake2b256": GAIN_RESIDUAL_DIGESTS[phase],
                "comparison_basis": "independent key epochs and encryptions; post-tree gain is a matched negative",
                "square_towers": [20, 19],
                "matched_schedule": {"rotation_keys": [32, 64, 256, 512, 2048], "relinearization_keys": 1,
                                     "key_switches": 9},
                "ideal_slot_bounds_not_noise": {"pre_rescale_square": 1, "boosted_terminal": 2048},
            }
        elif matched:
            comparison_report = {
                "operand_blake2b256": REDUCTION_OPERAND_DIGESTS[phase],
                "gain": REDUCTION_GAIN,
                "clear_reduction_geometry": _reduction_geometry(clear[0]),
            }
        else:
            comparison_report = _compare(comparison, observed, clear, gamma[phase])
        if ordered:
            comparison_report.update({
                "executable_suffix_blake2b256": REDUCTION_ORDER_DIGESTS,
                "comparison_basis": "independent key epochs and encryptions; identity is context only",
                "matched_schedule": {"rotation_keys": [32, 64, 256, 512, 2048], "relinearization_keys": 1,
                                     "key_switches": 9, "additions": 7},
            })
        return {
            "scope": "generated RMS terminal diagnostics; no composed precision qualification",
            "fixture_sha256": FIXTURE_SHA256, "plan_sha256": PLAN_SHA256,
            "comparison": comparison, "phase": phase, "replicate": replicate,
            "independent_encryptions": True,
            "stages": reports,
            **comparison_report,
            **({"masked_vs_ideal_rms": _full_slot_errors(observed[1], expected[phase, 0])}
               if comparison == "gamma-mask" else {}),
        }

    return supervise_ckks_control(measure, quote, stage_report=_encode_report, deadline=deadline)


def main():
    deadline = monotonic() + TIMEOUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openfhe-probe", type=Path)
    parser.add_argument("--comparison", choices=COMPARISONS)
    parser.add_argument("--phase", choices=(0, 1), type=int)
    parser.add_argument("--replicate", choices=(0, 1), type=int)
    args = parser.parse_args()
    selector = (args.comparison, args.phase, args.replicate)
    if args.openfhe_probe is None and all(value is None for value in selector):
        print(json.dumps(clear_report(), indent=2, allow_nan=False))
        return
    if args.openfhe_probe is None or any(value is None for value in selector):
        parser.error("native diagnostics require --openfhe-probe, --comparison, --phase and --replicate")
    report = live(args.openfhe_probe.resolve(strict=True), *selector, deadline=deadline)
    if monotonic() >= deadline:
        raise TimeoutError("generated RMS command deadline expired before publication")
    print(report, end="")


if __name__ == "__main__":
    main()
