"""Search bounded, executable gated regions and audit rejected protocol splices.

Run from the repository root with ``uv run --no-sync python -m
examples.benchmarks.mixed_protocol_region --fusefss PATH --puma PATH``.
All timings are unshaped local measurements. Counts keep their native scope.
"""

import argparse
from dataclasses import asdict, dataclass
from decimal import Decimal, localcontext
from itertools import product
import json
from pathlib import Path
import struct
import subprocess
from time import perf_counter

from pllm import _native
from pllm.metrics import benchmark_operator
from pllm.nonlinear import LogRowGatedMultiplyQ9, MaskedWireGatedMultiplyQ12
from pllm.protocols import ReplicatedSecretMultiply


ROOT = Path(__file__).resolve().parents[2]
STAGES = ("activation", "multiply", "rescale")
RING50 = 1 << 50
GATE = (-4096, 4096)
UP = (4096, -4096)

OWNERS = {
    "compiler": (
        "crates/pllm-compiler/src/lib.rs: Representation, validate_tensor, region intent and kernel selection",
        "crates/pllm-core/src/edge_contract.rs: shape, scale, interpretation, source and use identities",
        "python/pllm/protocols/_conversion_declarations.py: declarations do not supply executors",
    ),
    "sigma": (
        "examples/papers/sigma.py: source-order Ring50/Q12 and consuming share-to-common-mask",
        "crates/pllm-garble/src/masked_wire_reference: typed owner-local masked wires, TR, GapARS, DReLU",
        "python/pllm/metrics/masked_wire.py: Q24 entry, exact early floors, Q12 residual-table gated fixture",
    ),
    "fusefss": (
        "examples/papers/fusefss.py: D13 Q12 edge profile and one-use dealer material",
        "crates/pllm-garble/src/fusefss_backend/conversions.rs: D8 ARS/TR, extension, B2A, Multiply",
        "crates/pllm-garble/examples/support/fusefss_silu_process.rs: gated projection composition",
    ),
    "puma": (
        "examples/papers/puma.py: 3-party Ring64/Q18, pairwise PRSS, fresh quarter-gap stochastic truncation",
        "crates/pllm-compiler/src/replicated_decoder/program.rs: replicated source/body program binding",
        "crates/pllm-python/src/puma_primitives.rs: raw ring product, no rescale or transport",
        "crates/pllm-core/examples/puma_softmax_probe.rs: separate replicated Q18 attention chain",
    ),
    "garbling": (
        "crates/pllm-compiler/src/lib.rs: model-bound gated Q7 method and one-use evaluator bindings",
        "crates/pllm-garble/src/mixed_gated.rs: in-program random OT, additive/Boolean bridges, Beaver, rounding",
        "python/pllm/metrics/mixed_gated.py: independent integer oracle and per-stage accounting",
    ),
}


@dataclass(frozen=True)
class Edge:
    representation: str
    numeric: str


@dataclass(frozen=True)
class Stage:
    name: str
    program: str
    before: Edge
    after: Edge
    online_roles: int
    trust: str
    correlation: str
    one_use: bool = True
    offline_material_bytes: int | None = None


def gated_stages(program, activation, raw, output, roles, trust, correlations, material=(None,) * 3):
    edges = (activation, activation, raw, output)
    return tuple(
        Stage(name, program, edges[i], edges[i + 1], roles, trust, correlations[i],
              offline_material_bytes=material[i])
        for i, name in enumerate(STAGES)
    )


def splice_errors(left, right):
    """Only installed in-program wires are admitted; no implicit clear handoff."""
    errors = []
    if left.after.representation != right.before.representation:
        errors.append("representation")
    if left.after.numeric != right.before.numeric:
        errors.append("numeric profile (ring, scale, signed rounding and operation order)")
    if left.online_roles != right.online_roles or left.trust != right.trust:
        errors.append("party count or trust")
    if not left.one_use or not right.one_use:
        errors.append("one-use correlation required")
    if left.program != right.program:
        errors.append("no executable producer-bound, consuming correlation bridge")
    return errors


def search(candidates, allowed_programs, score, *, memory=None, max_memory=None):
    """Enumerate complete paths before scoring; missing costs remain unranked."""
    choices = [[s for s in candidates if s.name == name and s.program in allowed_programs]
               for name in STAGES]
    legal = {}
    rejected = 0
    memory_rejected = set()
    for path in product(*choices):
        if not all(s.one_use for s in path) or any(
            splice_errors(a, b) for a, b in zip(path, path[1:])
        ):
            rejected += 1
            continue
        program = path[0].program
        if max_memory is not None:
            estimate = (memory or {}).get(program)
            if estimate is None or estimate > max_memory:
                memory_rejected.add(program)
                continue
        legal[program] = score.get(program)
    ranked = sorted((cost, name) for name, cost in legal.items() if cost is not None)
    return {"legal": legal, "rejected": rejected, "memory_rejected": sorted(memory_rejected),
            "winner": ranked[0][1] if ranked else None}


def run_native_fixture(binary, *args, payload=None):
    result = subprocess.run(
        [str(binary.resolve()), *args], input=payload, capture_output=True,
        text=True, check=True, timeout=30,
    )
    return json.loads(result.stdout)


def floor_q12_oracle():
    with localcontext() as context:
        context.prec = 80
        corrections = []
        for gate in GATE:
            x = Decimal(min(abs(gate // 64), 1023)) / 64
            corrections.append(int(4096 * x / (1 + x.exp())))
    return tuple((max(g, 0) - r) * u // 4096
                 for g, u, r in zip(GATE, UP, corrections, strict=True))


def sigma_fusefss(binary):
    """Same signed Q12 outputs on an exact-lift fixture, distinct internal semantics."""
    expected = floor_q12_oracle()
    lifted = tuple(tuple(word << 12 for word in values) for values in (GATE, UP))
    sigma = benchmark_operator(MaskedWireGatedMultiplyQ12(), lanes=2, samples=1,
                               inputs=dict(zip(("gate_q24", "up_q24"), lifted, strict=True)))
    actual, _ = _native.masked_wire_benchmark(
        *(struct.pack("<2q", *values) for values in lifted), b"m" * 32, b"r" * 32,
    )
    if struct.unpack("<2q", actual) != expected:
        raise RuntimeError("SIGMA disagrees with the independent Q12 oracle")
    fuse = {}
    for split, name in [(False, "fuse-ars"), (True, "fuse-tr-extend")]:
        # Public Q0 identity preserves raw words at the fixture boundary.
        request = [GATE, UP, 2, 2, [1, 0, 0, 1], split]
        report = run_native_fixture(binary, "--process-projection", payload=json.dumps(request))
        if report["outputs"] != [word % RING50 for word in expected]:
            raise RuntimeError("FuseFSS disagrees with the independent Q12 oracle")
        report["peak_memory_bytes"] = None
        report["offline_rounds"] = None
        fuse[name] = report
    return {"signed_q12_outputs": expected, "sigma": sigma.to_dict(), "fusefss": fuse}


def puma_fixture(binary):
    raw_product = benchmark_operator(ReplicatedSecretMultiply(), lanes=2, samples=1,
                                     geometry={"primitive": "ring_product"})
    # Zero values force a zero context regardless of stochastic floor choices.
    attention = run_native_fixture(
        binary, payload=json.dumps([[0, 0], [0] * 128]) + "\n",
    )
    weights = attention["weights_q18"]
    half = 1 << 17
    if (attention["context_q18"] != [0] * 64 or len(weights) != 2
            or max(abs(weight - half) for weight in weights) > 1):
        raise RuntimeError("PUMA attention violates the zero-value/equal-score fixture")
    return {"raw_product": raw_product.to_dict(), "attention": attention}


def refuses(call, text):
    try:
        call()
    except ValueError as error:
        if text in str(error):
            return str(error)
        raise
    raise RuntimeError(f"native boundary accepted invalid operation: {text}")


def garbled_q7():
    config = {
        "hidden_act": "silu", "hidden_size": 2, "intermediate_size": 1,
        "max_position_embeddings": 8, "model_type": "qwen2", "num_attention_heads": 1,
        "num_hidden_layers": 1, "num_key_value_heads": 1, "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0, "tie_word_embeddings": True, "vocab_size": 8,
    }
    plan = _native.lower_model(json.dumps(config).encode(), 1, 1, 1)

    def lower(mode, method):
        return _native.lower_gated_multiply_q7(plan, mode, method, "pllm/scalar/v1", 1)[0]

    reports = {}
    for method in ("pllm/r03-crt/v1", "pllm/binary-table/v1"):
        region = lower("prefill", method)
        start = perf_counter()
        material = region.prepare_material()
        payload = material.evaluator_payload
        offline_seconds = perf_counter() - start
        if method == "pllm/r03-crt/v1":
            # An authentic payload is retired before checking the target region.
            sacrificial = region.prepare_material()
            foreign = lower("decode", method)
            wrong_region = refuses(lambda: foreign.prepare_evaluator(sacrificial.evaluator_payload), "region")
            burned = refuses(lambda: region.prepare_evaluator(sacrificial.evaluator_payload), "already bound")
        start = perf_counter()
        evaluator = region.prepare_evaluator(payload)
        bind_seconds = perf_counter() - start
        rebound = refuses(lambda: region.prepare_evaluator(payload), "already bound")
        start = perf_counter()
        gate, up = material.encode_gate(-65), material.encode_up(127)
        output = evaluator.evaluate(gate, up)
        value = material.decode(output)
        online_seconds = perf_counter() - start
        # Python integer round on exact binary fractions implements ties-to-even.
        activated = round(((-65) ** 2 + 256 * -65) / 512)
        if value != round(activated * 127 / 128):
            raise RuntimeError("garbled Q7 chain differs from the fixed integer fixture")
        replay = refuses(lambda: evaluator.evaluate(gate, up), "already consumed")
        reports[method] = {
            "output_q7": value, "region_digest": region.digest,
            "offline_evaluator_payload_bytes": len(payload),
            "online_label_payload_bytes": len(gate) + len(up) + len(output),
            "online_client_evaluator_logical_exchanges": 1, "online_peer_rounds": 0,
            "offline_transport_rounds": None, "peak_rss_bytes": None,
            "offline_issue_seconds": offline_seconds, "offline_bind_seconds": bind_seconds,
            "online_seconds": online_seconds,
            "rebind_rejection": rebound, "evaluation_replay_rejection": replay,
        }
    return {"methods": reports, "foreign_region_rejection": wrong_region,
            "foreign_region_material_retired": burned}


def logrow_fixture():
    reports = {
        name: benchmark_operator(LogRowGatedMultiplyQ9(**params), lanes=2, samples=1)
        for name, params in (("logrow-garbled", {}), ("logrow-mixed", {"backend": "mixed"}))
    }
    plain, mixed = reports.values()
    if (plain.numeric_contract_digest != mixed.numeric_contract_digest
            or plain.quality != mixed.quality or plain.quality.exact_integer_outputs != 2):
        raise RuntimeError("LogRow controls disagree on the exact profile oracle")
    return {name: report.to_dict() for name, report in reports.items()}


def compiler_rejection():
    source = (ROOT / "schemas/fixtures/compile-request.valid.json").read_bytes()
    _native.compile_plan(source)
    document = json.loads(source)
    document["operations"][0]["input_representation"] = "additive_share"
    encoded = json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
    diagnostics = json.loads(refuses(lambda: _native.compile_plan(encoded), "E_REPRESENTATION"))
    return next(item for item in diagnostics if item["code"] == "E_REPRESENTATION")


def candidate_stages(logrow):
    common = "common additive masked"
    additive = "two additive shares"
    labels = "arithmetic/Boolean labels"
    fss = Edge(additive, "FuseFSS D13 ring50 Q12")
    sigma = Edge(common, "SIGMA SDK ring50 Q12 early-floor residual")
    q7 = Edge(labels, "compiler Q7 quadratic with ties-to-even activation and product rescaling")
    stages = []
    for name, value, wide, roles, trust, correlations in (
        ("sigma", sigma, "SIGMA ring50 Q24 product", 2, "local one-use dealer",
         ("masked DCF/DPF and XOR predicate selection", "negative-mask triples", "fresh exact floor masks")),
        ("fuse-ars", fss, "FuseFSS ring50 Q24 product", 2, "local one-use dealer",
         ("source-table FSS DCF/DPF", "fresh FSS multiply correlation", "same-ring exact ARS keys")),
        ("fuse-tr-extend", fss, "FuseFSS ring50 Q24 product", 2, "local one-use dealer",
         ("source-table FSS DCF/DPF", "fresh FSS multiply correlation", "reduced-ring TR then sign extension keys")),
        ("q7-crt", q7, "compiler Q7 CRT widened product", 1, "client garbler; in-process evaluator",
         ("arithmetic labels", "CRT product labels", "bound output labels")),
        ("q7-binary", q7, "compiler Q7 binary widened product", 1, "client garbler; in-process evaluator",
         ("Boolean lookup labels", "garbled product labels", "bound output labels")),
    ):
        stages.extend(gated_stages(name, value, Edge(value.representation, wide), value, roles, trust, correlations))
    for name, report in logrow.items():
        keys = {op: a + b for op, a, b in report["resources"]["key_payload_bytes_by_operation"]}
        if name == "logrow-garbled":
            material = (keys["client_encodings"] + keys["logrow_lookup"] + keys["up_rescale"] +
                        keys["constant_labels"], keys["multiply"], keys["output_rescale_sign"])
            edge = Edge(labels, "LogRow Q9, Q18 input; digest " + report["numeric_contract_digest"])
            roles, trust = 1, "client garbler; in-process evaluator"
            correlations = ("garbled lookup/labels", "garbled product labels", "garbled nearest rounding")
        else:
            material = tuple(keys[op] for op in ("logrow_input_conversion", "beaver_multiply", "output_rounding"))
            edge = Edge(additive, "LogRow Q9, Q18 input; digest " + report["numeric_contract_digest"])
            roles, trust = 2, "in-process dealer, two separately owned shares"
            correlations = ("random OT + Boolean-to-arithmetic", "fresh Beaver triples", "fresh OT + output rounding")
        if sum(material) != sum(report["resources"]["raw_key_payload_bytes_per_party"]):
            raise RuntimeError(f"{name} stage attribution does not conserve raw material")
        wide = Edge(edge.representation, "LogRow widened product, " + report["numeric_contract_digest"])
        stages.extend(gated_stages(name, edge, wide, edge, roles, trust, correlations, material))
    stages.append(Stage(
        "multiply", "puma", Edge("replicated adjacent share pair", "PUMA ring64 Q18 operands"),
        Edge("replicated adjacent share pair", "PUMA ring64 Q36 unscaled product"), 3,
        "pairwise PRSS; honest majority", "per-operation PRSS counters and single rotation",
    ))
    return stages


def experiment(fusefss_binary, puma_binary):
    q12 = sigma_fusefss(fusefss_binary)
    puma = puma_fixture(puma_binary)
    q7 = garbled_q7()
    logrow = logrow_fixture()
    stages = candidate_stages(logrow)
    local = [min((s for s in stages if s.name == name and s.program in logrow),
                 key=lambda s: s.offline_material_bytes) for name in STAGES]
    offline = {name: sum(report["resources"]["raw_key_payload_bytes_per_party"])
               for name, report in logrow.items()}
    peer = {name: sum(report["resources"]["peer_frame_bytes_by_direction"])
            for name, report in logrow.items()}
    logrow_resources = {name: report["resources"] for name, report in logrow.items()}
    logrow_memory = {name: resources["protocol_allocation_estimate_bytes"]
                     for name, resources in logrow_resources.items()}
    fuse = q12["fusefss"]
    q7_programs = {"q7-crt": "pllm/r03-crt/v1", "q7-binary": "pllm/binary-table/v1"}
    return {
        "link": "local in-process or Unix sockets; no shaped WAN measurements",
        "owners": OWNERS,
        "cost_scope": {
            "offline": "raw correlation/label sizes or emitted evaluator packets, per fixture; no common physical wire count",
            "online": "peer frames, typed bytes or label payloads as named; client paths separate",
            "rounds": "native peer dependency rounds; offline distribution rounds unreported, not zero",
            "memory": "native allocation estimates or per-role ledger peaks where available; no measured RSS",
            "repetitions": "one bounded sample per arm; locally measured time is descriptive",
        },
        "stages": [asdict(stage) for stage in stages],
        "search": {
            "all_paths_structural_only": search(stages, {s.program for s in stages}, {}),
            "logrow_offline_raw_bytes": search(stages, set(logrow), offline),
            "logrow_online_peer_rounds_then_frames": search(stages, set(logrow), {
                name: (resources["peer_rounds"], peer[name]) for name, resources in logrow_resources.items()}),
            "logrow_offline_under_20mib_allocation_estimate": search(
                stages, set(logrow), offline, memory=logrow_memory, max_memory=20 << 20),
            "logrow_two_share_policy": search(stages, {"logrow-mixed"}, offline),
            "fuse_offline_dealer_packet_bytes": search(stages, set(fuse), {
                name: report["dealer_packet_bytes"] for name, report in fuse.items()}),
            "fuse_online_peer_rounds_then_frames": search(stages, set(fuse), {
                name: (report["peer_rounds"], report["peer_frame_bytes"]) for name, report in fuse.items()}),
            "q7_offline_evaluator_payload_bytes": search(stages, set(q7_programs), {
                name: q7["methods"][method]["offline_evaluator_payload_bytes"]
                for name, method in q7_programs.items()}),
        },
        "logrow_local_greedy_raw_bytes": {
            "stages": [s.program for s in local],
            "hypothetical_bytes_before_bridges": sum(s.offline_material_bytes for s in local),
            "boundary_errors": [splice_errors(a, b) for a, b in zip(local, local[1:])],
        },
        "rejected_splices": [
            {"from": a.program, "to": b.program, "after_stage": a.name, "why": splice_errors(a, b)}
            for before, after in zip(STAGES, STAGES[1:])
            for a in stages if a.name == before
            for b in stages if b.name == after and a.program != b.program
        ],
        "native_rejections": {"compiler": compiler_rejection()},
        "local_measurements": {"q12": q12, "puma": puma, "q7": q7, "logrow": logrow},
        "gaps": [
            "Matching Q12 output on the exact-lift fixture gives no transferable protected intermediate.",
            "PUMA's modular product leaf lacks matching activated inputs and an exact-floor continuation.",
            "Whole-arm comparisons span different trust topologies only where explicitly allowed; no privacy-equivalence claim.",
            "No cross-program issuer, ownership/custody transfer, reviewed numeric conversion or composed security proof.",
            "Internal mixed LogRow bridges execute in one bound local program; no standalone bridge transport codec.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fusefss", type=Path, required=True, help="existing fusefss_silu executable")
    parser.add_argument("--puma", type=Path, required=True, help="existing puma_softmax_probe executable")
    args = parser.parse_args()
    print(json.dumps(experiment(args.fusefss, args.puma), indent=2))


if __name__ == "__main__":
    main()
