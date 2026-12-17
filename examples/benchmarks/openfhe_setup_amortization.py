"""Compare public HE setup and packed work without opening a checkpoint.

Run small generated SEAL controls and/or pass existing aggregate reports:
    uv run --no-sync python -m examples.benchmarks.openfhe_setup_amortization \
        --seal-control --artifact compact48=target/.../generated.json

Artifact arms: compact48, pre64, trained-pre64, cachemir, thor, nexus, bumblebee.
Each arm retains its workload and evidence scope; this is not a method ranking.
"""

import argparse
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from struct import unpack_from
from tempfile import TemporaryDirectory
from time import perf_counter

from pllm.deployment.wan import BENCHMARK_WAN
from pllm.runtime import ckks_diagonal_chain as chain
from pllm.runtime import ckks_reference as ckks
from pllm.runtime.framing import encode_frame

from examples.benchmarks.openfhe_packed_schedule import PackedSchedule


_ARMS = ("compact48", "pre64", "trained-pre64", "cachemir", "thor", "nexus", "bumblebee")
_OPCODES = ("add", "multiply", "add_scalar", "multiply_plain", "negate", "rotate", "add_vector")
_SEAL_PROFILE = dict(depth=2, rotation_steps=(), relinearization=True, live_ciphertexts=4)
_CELLS = ((1, 1), (4, 1), (4, 2))


def transfer_floor(flows):
    """Bandwidth-only lower bound for concurrently eligible directed payloads."""
    totals = Counter()
    for source, destination, size in flows:
        if type(size) is not int or size < 0:
            raise ValueError("invalid directed byte count")
        source, destination = map(BENCHMARK_WAN.party_for, (source, destination))
        if source != destination:
            totals[source, "upload"] += size
            totals[destination, "download"] += size
    return max((
        size * 8 / (1e6 * getattr(BENCHMARK_WAN.access(party), f"{direction}_mbps"))
        for (party, direction), size in totals.items()
    ), default=0.0)


def _transfer(setup_bytes, groups, *, setup_reply_bytes=0, delayed_replies=False):
    """Compare overlapping capacities with schedule-imposed message barriers."""
    setup = ("client", "evaluator", setup_bytes)
    ready = ("evaluator", "client", setup_reply_bytes)
    uploads = [("client", "evaluator", group["request_bytes"]) for group in groups]
    downloads = [("evaluator", "client", group["reply_bytes"]) for group in groups]
    setup_seconds = transfer_floor([setup]) + transfer_floor([ready])
    if delayed_replies:
        # Q54 stages replies locally and publishes only after all inputs.
        online_seconds = transfer_floor(uploads) + transfer_floor(downloads)
    else:
        # Fixed client request -> reply before the next request.
        online_seconds = sum(transfer_floor([flow]) for flow in [*uploads, *downloads])
    return {
        "scope": "payload bandwidth lower bounds; no RTT, compute, or protocol overhead beyond counted bytes",
        "setup_only_seconds": setup_seconds,
        "ordered_online_seconds": online_seconds,
        "ordered_cold_seconds": setup_seconds + online_seconds,
        "full_duplex_seconds_if_all_flows_eligible": transfer_floor([setup, ready, *uploads, *downloads]),
    }


def attention_plans(arm):
    """Count actual packed OpenFHE attention-plan records; no native execution."""
    if arm not in ("cachemir", "thor", "nexus"):
        raise ValueError("unsupported packed attention recipe")
    groups = []
    for ordinal, (rows, prefix) in enumerate(chain.SHAPES):
        schedule = PackedSchedule(4096, chain.OUTPUT_DEPTH + 2)
        output = chain.evaluate(schedule, 0, 1, 2, ordinal=ordinal,
                                nexus=arm == "nexus", projected=True)
        program = schedule.encode(output)
        counts = Counter(_OPCODES[unpack_from("<H", record)[0]] for record in schedule.records)
        groups.append({"rows": rows, "prefix": prefix, "records_by_opcode": dict(counts),
                       "packed_records": sum(counts.values()), "plan_bytes": len(program)})
    return {
        "scope": "generated one-head OpenFHE attention and projection plan only; counts exclude "
                 "resident KV maintenance, residual, refresh, terminal square and native key switching",
        "groups": groups,
    }


@dataclass(frozen=True)
class _PublicEpoch:
    """Benchmark-only owner of the live public evaluator for a single bounded epoch."""

    provider: ckks.Provider
    plan: bytes
    epoch: bytes

    def evaluate(self, plan, epoch, frame, operation):
        if (plan, epoch) != (self.plan, self.epoch):
            self.provider.retire()
            raise ValueError("incompatible public setup plan or epoch")
        return self.provider.evaluate(frame, operation)


def _seal_epoch(seal, native, directory, rows, layers, groups, *, first_group=0, measure_reload=False):
    # Each layer is an elementwise square. Layers share ring parameters but
    # different row/layer contracts produce distinct plan bindings.
    plan = sha256(f"pllm/he-setup-square/v1:{rows}:{layers}".encode()).digest()
    client, frames, metadata = ckks.setup_client(
        seal, native, directory, queries=groups, binding=plan, **_SEAL_PROFILE,
    )
    provider = None
    try:
        def import_public():
            started = perf_counter()
            imported = ckks.import_provider(
                seal, directory, client.parameters, client.session, client.binding, groups,
                lambda name, size: frames[name],
            )
            return imported, perf_counter() - started

        provider, initial_import_seconds = import_public()
        binding = _PublicEpoch(provider, client.binding, client.session)
        results = []
        for ordinal in range(groups):
            # Fresh plaintext and ciphertext for every ordinal; check padding too.
            values = [(lane + 1 + first_group + ordinal) / 16 for lane in range(rows)]
            started = perf_counter()
            request = client.request(values)
            encrypt_seconds = perf_counter() - started
            evaluator_seconds = 0.0
            counts_before = provider.arithmetic.counts.copy()

            def evaluate(arithmetic, value):
                nonlocal evaluator_seconds
                started = perf_counter()
                for _ in range(layers):
                    value = arithmetic.multiply(value, value)
                evaluator_seconds = perf_counter() - started
                return value

            started = perf_counter()
            reply = binding.evaluate(client.binding, client.session, request, evaluate)
            provider_seconds = perf_counter() - started
            started = perf_counter()
            output = client.receive(reply, output_depth=layers)
            decrypt_seconds = perf_counter() - started
            expected = [value ** (2**layers) for value in values]
            error = max(abs(value - wanted) for value, wanted in
                        zip(output, expected + [0.0] * (len(output) - rows), strict=True))
            if not isfinite(error) or error > 1e-5:
                raise ValueError("generated SEAL square failed the packed slot oracle")
            counts = provider.arithmetic.counts - counts_before
            results.append({
                "rows": rows, "layers": layers, "ordinal": ordinal, "group": first_group + ordinal,
                "request_bytes": len(request),
                "reply_bytes": len(reply), "operations": dict(counts), "max_abs_error": error,
                "evaluator_compute_seconds": evaluator_seconds, "provider_seconds": provider_seconds,
                "client_encrypt_seconds": encrypt_seconds, "client_decrypt_seconds": decrypt_seconds,
            })
        if provider.alive or client.alive:
            raise ValueError("bounded SEAL epoch did not retire")
        del binding, provider
        provider = None
        reload_seconds = None
        setup_bytes = sum(metadata["setup_frame_bytes"].values())
        if measure_reload:
            # Drop the initial provider before importing the same public frames
            # into a separate local context. Import-only: no ciphertext replay,
            # no continued ordinal sequence, and no additional WAN delivery.
            provider, reload_seconds = import_public()
        return {
            "client_context_keygen_and_serialization_seconds": metadata["setup_seconds"],
            "initial_provider_import_seconds": initial_import_seconds,
            "public_delivery_bytes": setup_bytes, "public_frame_bytes": metadata["setup_frame_bytes"],
            "local_reimport_seconds": reload_seconds,
            "local_reimport_bytes": setup_bytes if measure_reload else None,
            "groups": results,
        }
    finally:
        client.retire()
        if provider is not None:
            provider.retire()


def seal_control():
    """Small optional generated SEAL measurement, using the installed Python API."""
    import _sealapi_cpp as seal
    from pllm import _native as native

    cells = []
    for rows, layers in _CELLS:
        with TemporaryDirectory(prefix="he-setup-") as scratch:
            directory = Path(scratch)
            cold = [_seal_epoch(seal, native, directory, rows, layers, 1, first_group=group)
                    for group in range(2)]
            warm = _seal_epoch(seal, native, directory, rows, layers, 2, measure_reload=True)
        cells.append({"rows_per_group": rows, "layers_per_group": layers,
                      "fresh_epoch_per_group": cold, "single_epoch_resident": warm,
                      "online_uses": 2, "fresh_setup_deliveries": 2, "resident_setup_deliveries": 1,
                      "fresh_imports": 2, "resident_imports": 1,
                      "fresh_public_delivery_bytes": sum(epoch["public_delivery_bytes"] for epoch in cold),
                      "resident_public_delivery_bytes": warm["public_delivery_bytes"]})
    return {"scope": "local generated SEAL squares over one ciphertext; no Qwen or OpenFHE inference",
            "cells": cells}


def _q54(arm, report):
    from examples.benchmarks import openfhe_fixed_upstream as upstream

    trained = arm == "trained-pre64"
    compact = arm == "compact48"
    quote = report["resource_quote"] if trained else report["admission_estimate"]
    if trained:
        if (report["transport"], quote["wan"], quote["rms_rescale"]) != ("local", False, 4):
            raise ValueError("unexpected trained Q54 report profile")
        groups = [{"rows": rows, "prefix": prefix} for rows, prefix in quote["rows_and_prefixes"]]
        setup = None
        transfer = None
    else:
        pin = upstream._COMPACT48_PROVIDER_PIN if compact else upstream._RESCALED_RMS_PROVIDER_PIN
        if (tuple(quote["pins"]["provider"]) != pin
                or quote.get("compact48", False) is not compact):
            raise ValueError("unexpected generated Q54 plan")
        spool = quote["key_spool"]
        setup = {
            "evidence": "plan accounting; no Compact48/PRE64 import or keygen timers in aggregate report",
            "one_epoch_public_coefficient_bytes": spool["coefficient_bytes_on_disk"],
            "key_record_header_bytes": spool["pipe_binding_bytes"],
            "logical_import_bytes_including_reloads": spool["read_bytes"],
            "logical_reload_bytes": spool["reload_bytes"],
            "installed_keys_per_stage": spool["stage_key_counts"],
        }
        groups = [{
            "rows": phase["rows"], "prefix": phase["prefix"],
            "packed_records_per_source_subprogram": {
                name: phase[name]["operations"] for name in ("input_norm", "attention")
            },
            # Same packed ciphertext towers at all occupancies. Count only
            # encrypted coefficient payload, not admission/ACK/header traffic.
            "request_bytes": 2 * (upstream.Q + upstream.RESIDUAL_TOWERS) * (1 << 20),
            "reply_bytes": sum(quote["reply_frame_bytes"]),
        } for phase in quote["phases"]]
        transfer = _transfer(spool["coefficient_bytes_on_disk"] + spool["pipe_binding_bytes"],
                             groups, delayed_replies=True)
        transfer["scope"] += "; encrypted request coefficients, key records and reply frames only"
    if tuple((group["rows"], group["prefix"]) for group in groups) != upstream.TWO_DECODE_SHAPES:
        raise ValueError("unexpected Q54 4/1/1 report schedule")
    return {
        "source_kind": "trained" if trained else "generated", "transport": "historical local",
        "layers_measured": 1, "groups": groups, "setup": setup, "wan_estimate": transfer,
        "measurement": {
            "numeric_pass": all(report[field] is True for field in
                                ("comparison_pass", "terminal_numeric_pass", "residual_below_0_001")),
            "pre_role_preparation_seconds": report["preparation_seconds"],
            "role_run_and_assessment_seconds": report["elapsed_seconds"],
        },
        "reuse": "stage registry retains only shared public keys in the same epoch; evicted keys "
                 "are reloaded. Native roles retire keys and spool after the fixed request.",
    }


def _seal_attention(arm, report):
    marker = {
        "cachemir": "retains encrypted K/V",
        "thor": "degree-13 half-exponential",
        "nexus": "256th power",
    }[arm]
    scope = report["scope"]
    if (marker not in scope or (arm == "thor" and "retains encrypted K/V" in scope)
            or report["layer"] != 0 or report["selected_ids"] != report["fp32_selected_ids"]):
        raise ValueError("unexpected SEAL attention report profile or token parity")
    groups = [{
        "rows": phase["query_rows"], "prefix": phase["key_prefix"], "operations": phase["operation_counts"],
        "request_bytes": phase["request_bytes"], "reply_bytes": phase["reply_bytes"],
        "local_seconds_including_oracle": phase["seconds_with_oracle"],
    } for phase in report["phases"]]
    if tuple((group["rows"], group["prefix"]) for group in groups) != chain.SHAPES:
        raise ValueError("unexpected single-head SEAL attention schedule")
    setup_bytes = report["setup_bytes"]
    if setup_bytes + sum(g["request_bytes"] + g["reply_bytes"] for g in groups) != report["all_link_bytes"]:
        raise ValueError("SEAL attention report byte totals differ")
    ready_bytes = len(encode_frame({"status": "ready"}))
    return {
        "source_kind": "trained", "transport": "historical local", "layers_measured": 1,
        "groups": groups, "setup": {"combined_local_seconds": report["setup_seconds"], "wire_bytes": setup_bytes,
                                  "scope": "client setup, transport, provider imports and ready barrier combined"},
        "wan_estimate": _transfer(setup_bytes - ready_bytes, groups, setup_reply_bytes=ready_bytes),
        "reuse": "same evaluator and public keys for prefill/decode; CacheMir also retains session K/V "
                 "that cannot be carried across requests. No second cold setup or reload was measured.",
    }


def _bumblebee(report):
    if report["complete"] is not True or report["source_kind"] != "checkpoint" or report["profile"] != "int8":
        raise ValueError("expected complete trained BumbleBee wide K append report")
    rows = [{
        "phase": row["phase"], "position": row["position"],
        "request_bytes": row["query_bytes"], "reply_bytes": row["reply_bytes"],
        "local_operator_seconds": row["local_operator_seconds"],
    } for row in report["rows"]]
    if [(row["phase"], row["position"]) for row in rows] != [
        ("prefill", 0), ("prefill", 1), ("prefill", 2), ("prefill", 3), ("decode", 4),
    ]:
        raise ValueError("unexpected BumbleBee row schedule")
    return {
        "source_kind": "trained", "transport": "historical local", "layers_measured": 1, "rows": rows,
        "scope": "bound layer-0 K projection and lift, one BFV query per row, not packed CKKS attention",
        "bfv_total_bytes_including_setup_and_weights": report["bfv_bytes"],
        "peer_inner_lift_bytes": report["inner_lift_bytes"], "one_use_lift_pairs": report["spent_lift_pairs"],
        "local_wall_seconds": report["wall_seconds"],
        "wan_estimate": _transfer(0, rows) | {
            "scope": "partial BFV online query/reply only; setup, weights and peer lift excluded",
            "setup_only_seconds": None, "ordered_cold_seconds": None,
        },
        "reuse": "same BFV setup within the measured request; fresh query, masks and lift pairs per row. "
                 "Aggregate mixes BFV setup with public weight delivery; no isolated reload or setup time.",
    }


def _bounded_read(path):
    with path.open("rb") as stream:
        raw = stream.read((1 << 20) + 1)
    if len(raw) > 1 << 20:
        raise ValueError("expected an aggregate HE benchmark artifact of at most 1 MiB")
    return raw


def post_mlp_imports(path):
    """Read historical generated 42-bit post-MLP key transitions only."""
    raw = _bounded_read(path)
    log = raw.decode()
    transitions = re.findall(
        r"^CKKS continuation: installed_keys=(\d+) imports_bytes=(\d+) "
        r"reload_bytes=(\d+) transition_seconds=([0-9.]+)$", log, re.M,
    )
    records = [{"installed_keys": int(keys), "import_bytes": int(imported),
                "reload_bytes": int(reloaded), "transition_seconds": float(seconds)}
               for keys, imported, reloaded, seconds in transitions]
    if (len(records) != 11 or any(record["import_bytes"] != 310_378_496 for record in records)
            or sum(record["reload_bytes"] for record in records) != 1_551_892_480
            or max(record["installed_keys"] for record in records) != 3
            or "CKKS continuation: phase=1 cumulative_key_calls=200\n" not in log
            or "ValueError: encrypted RMS exceeds output bounds:" not in log):
        raise ValueError("unexpected generated 42-bit post-MLP transition log")
    return {
        "artifact": str(path), "sha256": sha256(raw).hexdigest(), "source_kind": "generated",
        "scope": "historical local OpenFHE 42-bit post-MLP control; final RMS numeric check failed; "
                 "transition includes retirement, spool read, decode, digest and registry import",
        "numeric_pass": False, "transitions": records,
        "total_transition_seconds": sum(record["transition_seconds"] for record in records),
        "total_import_bytes_including_reloads": sum(record["import_bytes"] for record in records),
        "total_reload_bytes": sum(record["reload_bytes"] for record in records),
        "reload_transition_seconds": sum(record["transition_seconds"] for record in records
                                         if record["reload_bytes"]),
    }


def comparison(artifacts=(), *, run_seal=False, post_mlp_log=None):
    historical = {}
    for arm, path in artifacts:
        if arm not in _ARMS or arm in historical:
            raise ValueError(f"unknown or duplicate artifact arm: {arm}")
        raw = _bounded_read(path)
        report = json.loads(raw)
        if arm in ("compact48", "pre64", "trained-pre64"):
            result = _q54(arm, report)
        elif arm == "bumblebee":
            result = _bumblebee(report)
        else:
            result = _seal_attention(arm, report)
        historical[arm] = {"artifact": str(path), "sha256": sha256(raw).hexdigest(), **result}
    return {
        "wan_conditions": BENCHMARK_WAN.to_spec(),
        "historical": historical,
        "missing_artifacts": [arm for arm in _ARMS if arm not in historical],
        "generated_openfhe_attention_plans": {arm: attention_plans(arm) for arm in ("cachemir", "thor", "nexus")},
        "generated_local_seal_control": seal_control() if run_seal else None,
        "historical_openfhe_post_mlp_imports": post_mlp_imports(post_mlp_log) if post_mlp_log else None,
        "limitations": [
            "Four prefill rows share one packed group. Decode changes the causal prefix; "
            "equal plan counts describe scheduled work, not an isolated per-extra-row timing.",
            "The two-layer marginal control is generated SEAL only. No trained or OpenFHE "
            "multilayer timing, whole-model scaling, or cross-epoch hot keys are supported.",
            "Q54 can overlap bounded ciphertext ingress with work on earlier groups. "
            "Its replies are delayed, and spool reloads are local; no compute/transfer overlap is priced.",
            "Cold Q54 totals include role setup and compute; historical attention phase times "
            "include oracle work. Neither is an isolated evaluator compute or key import measurement.",
            "SEAL and BFV artifacts cover distinct partial workloads. Local timings and WAN "
            "bandwidth floors are separate and must not be added as measured end-to-end latency.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal-control", action="store_true", help="run the small local generated SEAL control")
    parser.add_argument("--artifact", action="append", default=[], metavar="ARM=PATH", help=", ".join(_ARMS))
    parser.add_argument("--post-mlp-log", type=Path, help="existing generated 42-bit OpenFHE transition log")
    args = parser.parse_args()
    try:
        artifacts = []
        for argument in args.artifact:
            arm, separator, path = argument.partition("=")
            if not separator or not path:
                raise ValueError("artifact requires ARM=PATH")
            artifacts.append((arm, Path(path)))
        result = comparison(artifacts, run_seal=args.seal_control, post_mlp_log=args.post_mlp_log)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ImportError, KeyError, OSError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
