"""Benchmark reporting for the bounded repacked BFV embedding lookup."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import tempfile
import time

from pllm.runtime.packed_embedding import _DEGREE, _WIDTHS, lookup_sample
from .packed_embedding import _SOURCE
from .operator_benchmarks import (
    _sdk_digest, OperatorBenchmarkQuality, OperatorBenchmarkReport,
    OperatorBenchmarkResources, OperatorBenchmarkSample, OperatorCitation,
)

_PACKING_SOURCE = OperatorCitation(
    "bumblebee", "BumbleBee: Secure Two-party Inference Framework for Large Transformers",
    "https://eprint.iacr.org/2023/1678", "15583a86593998079d42b8b134dc4f4f5be9ca72a7ced8f31bba05f68893516a",
    "Section IV coefficient trace and Figure 6 FFT-style interleaving; independently adapted to BFV one-hot embedding outputs",
)
_FASTQUERY_SOURCE = OperatorCitation(_SOURCE.paper_id, _SOURCE.title, _SOURCE.url, _SOURCE.source_sha256,
    "Sections 2.2 and 4.1–4.2 one-hot, mixed-width and extracted-LWE output packing; explicit BFV trace/interleave and party-local half-gates adaptations, not SiRNN")


def run_variant(benchmark, table, token, source, texts, shape, public_setup, allocation):
    from pllm import _native, __version__
    import _sealapi_cpp as seal

    params = benchmark.component.get_params()
    repacking, party_local = params["repacking"], params["conversion"] == "party_local"
    # Both resident Galois-key copies, generation/serialization scratch, all
    # intermediate ciphertexts and one serial conversion were preflighted before
    # native table packing, public text construction or any HE/OT issuance.
    samples, reference, minimum_noise = [], None, None
    for index in range(benchmark.samples):
        cpu = time.process_time()
        start = time.perf_counter()
        expected = list(table[token * benchmark.lanes:(token + 1) * benchmark.lanes])
        clear = time.perf_counter() - start
        with tempfile.TemporaryDirectory(prefix="pllm-repacked-embedding-") as directory:
            output, stats, issuance, online, noise = lookup_sample(seal, _native, texts, shape, params["precision"], token,
                Path(directory), repacking, party_local, bytes.fromhex(benchmark.digest))
        if output != expected:
            raise RuntimeError("repacked embedding differs from independent signed row oracle")
        if reference is not None and reference != stats:
            raise RuntimeError("repacked embedding geometry changes across samples")
        reference = stats
        minimum_noise = noise if minimum_noise is None else min(minimum_noise, noise)
        samples.append(OperatorBenchmarkSample(issuance, online, clear, time.process_time() - cpu,
            tuple(stats["phases"]), public_setup_seconds=public_setup if index == 0 else 0.0))
    r = reference
    groups = len(shape["positions"])
    conversion_keys = tuple(groups * k for k in r["conversion"]["keys"])
    keys = tuple(sum(x) for x in zip(conversion_keys, r["context_keys"], r["galois_keys"]))
    frames = tuple(sum(p[i] for p in r["phases"]) for i in (0, 1))
    numeric = {"schema": "pllm.embedding.signed_integer.v1", "widths": _WIDTHS[params["precision"]],
               "output": "sign-extended selected row in ring32", "vocabulary_size": params["vocabulary_size"]}
    numeric_digest = "sha256:" + hashlib.sha256(json.dumps(numeric, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return OperatorBenchmarkReport(
        method="private-packed-embedding", configuration_json=json.dumps(benchmark.to_dict(), sort_keys=True, separators=(",", ":")),
        configuration_digest=benchmark.digest, numeric_contract_digest=numeric_digest,
        native_implementation_digest=shape["native_implementation_digest"], sdk_implementation_digest=_sdk_digest("repacked_embedding.py"),
        input_source=source, resources=OperatorBenchmarkResources(
            keys, tuple(k*8 for k in keys), frames, sum(frames)*8, len(r["phases"]), 0, allocation,
            2*_DEGREE + 4*len(_WIDTHS[params["precision"]]), groups*r["conversion"]["boundary"],
            role_names=("client-decryptor-and-conversion-evaluator", "provider-and-conversion-garbler") if party_local else
                       ("client-and-local-issuer", "provider-and-conversion-evaluator"),
            public_metadata_bytes_estimate=groups*r["conversion"]["metadata"],
            key_payload_bytes_by_operation=(("bfv-context-secret-and-public", *r["context_keys"]),
                ("repacking-galois-key-copies", *r["galois_keys"]), ("packed-share-conversion", *conversion_keys)),
            public_table_bytes_by_party=(0, len(table) + shape["coefficient_bytes"])),
        quality=OperatorBenchmarkQuality(benchmark.lanes*benchmark.samples, benchmark.lanes*benchmark.samples,
            "Independent Python signed-integer row oracle; fixed precision and numeric identity", 0.0, 0.0),
        samples=tuple(samples), citations=(_FASTQUERY_SOURCE, _PACKING_SOURCE) if repacking != "none" else (_FASTQUERY_SOURCE,),
        environment=(("platform",platform.platform()), ("python",platform.python_version()), ("pllm",__version__),
            ("native",shape["native_version"]), ("minimum_bfv_noise_budget_bits",str(minimum_noise))),
        limitations=(
            f"N=4096, t=8192; {r['rns_primes']} {r['coefficient_bits']}-bit key-context primes with SEAL TC128 validation; one {r['coefficient_bits']}-bit online data prime",
            f"Fresh setup delivery is {r['setup_delivery']} padded bytes per sample, separate from online frames; both public-key copies and client secret polynomial are charged",
            f"Complete trace/interleave uses {r['automorphisms']} public-geometry automorphisms per query; all other response coefficients receive uniform fresh masks",
            "Extracted-LWE PackLWEs uses native sample extraction, constant-term embedding and trace/interleave; FastQuery's full system and SiRNN are not reproduced" if repacking == "pack_lwes" else
            "Direct interleaving is a BumbleBee-derived alternative to extracted-LWE packing; repacking choice is explicit" if repacking == "interleave" else
            "Unrepacked control sends every full BFV reply ciphertext",
            "Party-local input/output shares use local-dealer random-OT correlations; distributed OT setup, SiRNN and authenticated role transport are absent" if party_local else
            "Local conversion issuer sees both shares; no distributed SiRNN conversion",
            "Every sample creates fresh HE keys and retires serial one-use conversion state; benchmark oracle alone reconstructs final words",
            "Honest-client one-hot assumption; no malicious-query proof, circuit privacy proof or independent cryptographic review",
            "Frames include HE query/reply plus actual conversion phases; material, setup delivery, boundary estimates and public metadata remain distinct",
            "Caller-owned integer codes; quantizer fitting, fine-tuning and full-checkpoint quality are separate",
            "Tied client output head still retains the complete matrix: embedding relocation releases zero client weight bytes",
            "No decoder placement, independent providers, physical-wire or measured whole-client RSS claim",
        ),
    )
