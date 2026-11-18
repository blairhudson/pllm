"""Fixed, bounded paper-related primitives, not full-paper reproductions.

Declared source cases are not installed availability. GKM/PUMA need matching
rebuilt Python/Native exports and authorized origin/correctness checks; equal
version strings are insufficient. List/help do not probe exports or backends.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
import sys


@dataclass(frozen=True)
class PrimitiveCase:
    module: str
    component: str
    kwargs: tuple[tuple[str, object], ...]
    lanes: int
    samples: int
    geometry: tuple[tuple[str, int | str], ...] | None
    scope: str
    exclusions: str
    optional_extra: str = "none"

    def factory(self):
        return getattr(import_module(self.module), self.component)(**dict(self.kwargs))


CASES = {
    "torus-lwe-identity-key-switch": PrimitiveCase(
        "pllm.protocols", "TorusLweIdentityKeySwitch", (), 4, 3, None,
        "ROSETTA-related NONSECURE toy IdentityKeySwitch-derived same-width 64->64; "
        "nIn=8, nOut=4, radix16, 8 digits, uniform +/-1 noise NOT Gaussian; "
        "public messages 0..3 quarter-encoded; SOURCE DEFINED, UNBUILT, UNRUN; "
        "requires matching rebuilt Python/Native exports and separate qualification",
        "not source-exact HE3DB 64->32, PBS, HomComp, source parameters, profile security, "
        "production or whole paper; not BFV/CKKS; logical sizes not wire/RSS",
    ),
    "normalized-squaring-reference": PrimitiveCase(
        "pllm.operators", "PolynomialSoftmaxReference", (("mode", "normalized_squaring"),),
        1, 3, (("width", 4),),
        "THOR-derived CLEAR component-reference; fixed public [-16,-2,0,16]; "
        "SOURCE DEFINED, UNBUILT, UNRUN; requires matching rebuilt Python/Native exports "
        "and separately authorized review/build/test/run",
        "not HE, full THOR, source fidelity, security, numeric/provider/profile or production authority; "
        "wire/RSS unknown; no full-wrapper 64 MiB claim",
    ),
    "raa-i8": PrimitiveCase(
        "pllm.protocols", "MaverickDelegatedLinear", (), 8, 3,
        (("rows", 64), ("columns", 64)),
        "signed-i8 RAA algebra; asymmetric ownership; uncertified privacy/verifier",
        "not FP8/BF16, checkpoint inference, or certified privacy",
    ),
    "rescale16-floor": PrimitiveCase(
        "pllm.nonlinear", "SharedRescale",
        (("bits", 16), ("shift", 7), ("rounding", "floor"),
         ("layout", "unfused"), ("backend", "prefix_dpf")),
        64, 3, None,
        "bounded 16-bit shift-7 floor rescale helper; public-fixture in-process control",
        "not ring50 SiLU or full FuseFSS protocol",
    ),
    "masked-wire-q12": PrimitiveCase(
        "pllm.nonlinear", "MaskedWireGatedMultiplyQ12", (("layout", "unfused"),),
        64, 3, None,
        "local CPU Q12 masked-wire gated multiply adaptation; in-process control",
        "not LayerNorm or full garbled-circuit protocol",
    ),
    "bfv-repacked-embedding": PrimitiveCase(
        "pllm.protocols", "PrivateEmbeddingLookup",
        (("vocabulary_size", 256), ("precision", "mixed_4_3_3"),
         ("repacking", "pack_lwes"), ("conversion", "party_local")),
        64, 3, None,
        "BFV mixed_4_3_3 pack_lwes embedding helper; party-local conversion, local dealer",
        "not full OLT or BumbleBee paper protocol", "pllm.run[he] (_sealapi_cpp)",
    ),
    "ckks-diagonal-reference": PrimitiveCase(
        "pllm.protocols", "PackedEncryptedLinear", (("rotation_keys", "single"),),
        4, 3, (("rows", 8), ("columns", 8)),
        "shared approximate CKKS diagonal reference; local in-process encrypted helper",
        "no paper-specific packing, refresh, or decoder; not CacheMir/NEXUS reproduction",
        "pllm.run[he] (_sealapi_cpp)",
    ),
    "gkm-q11-linear-core": PrimitiveCase(
        "pllm.protocols", "OpenWeightVerifiableOutsourcing", (), 1, 3,
        (("size", 8),),
        "bounded public binary32 Q11 linear CORE fixture; default FULL/DIRECT sharing, "
        "fixed_length_greedy; trusted publisher/local workers; declared source only, "
        "needs matching rebuilt Python/Native exports and authorized origin/correctness checks "
        "(version equality insufficient; not probed)",
        "not seeded sharing, lookup, trained source, full decoder, real transport, or security qualification",
    ),
    "puma-ring-product": PrimitiveCase(
        "pllm.protocols", "ReplicatedSecretMultiply", (), 4, 3,
        (("primitive", "ring_product"),),
        "explicit raw ring-product subset; three collocated roles, fresh OS session/PRSS, "
        "trusted local dealer; declared source only, needs matching rebuilt Python/Native "
        "exports and authorized origin/correctness checks (version equality insufficient; not probed)",
        "no claim of Q18-encoded fixture operands; not Q18 rescaling, full PUMA, "
        "privacy/noncollusion, or real transport",
    ),
}

PAPER_CASES = {
    "maverick": "raa-i8",
    "fusefss": "rescale16-floor",
    "sigma": "masked-wire-q12",
    "bumblebee": "bfv-repacked-embedding",
    "cachemir": "ckks-diagonal-reference",
    "nexus": "ckks-diagonal-reference",
    "gkm": "gkm-q11-linear-core",
    "puma": "puma-ring-product",
    "thor": "normalized-squaring-reference",
    "rosetta": "torus-lwe-identity-key-switch",
}

UNSUPPORTED = {}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--list", action="store_true", help="list static mappings without SDK imports")
    selection.add_argument("--paper", choices=tuple(PAPER_CASES))
    parser.add_argument("--output", type=Path, help="fresh report path; parent directory must exist")
    args = parser.parse_args(argv)
    if args.list:
        if args.output is not None:
            parser.error("--list cannot be combined with --output")
        for paper, case_id in PAPER_CASES.items():
            if case_id is None:
                print(f"{paper}: case=none; static availability=unsupported; optional extra=none; "
                      f"exclusions={UNSUPPORTED[paper]}")
            else:
                case = CASES[case_id]
                print(f"{paper}: case={case_id}; static availability=defined, execution unqualified; "
                      f"optional extra={case.optional_extra} (not probed); "
                      f"lanes={case.lanes}; samples={case.samples}; geometry={dict(case.geometry or ())}; "
                      f"scope={case.scope}; exclusions={case.exclusions}")
        return 0

    case_id = PAPER_CASES[args.paper]
    if case_id is None:
        parser.error(f"{args.paper}: {UNSUPPORTED[args.paper]}")
    if "PLLM_HOST_SOURCE_CONFIG" in os.environ:
        parser.error("PLLM_HOST_SOURCE_CONFIG must be absent for public-fixture invocation; refusing before SDK imports")
    if args.output is not None:
        if args.output.exists() or args.output.is_symlink():
            parser.error("output exists or is a symlink; choose a fresh report path")
        if not args.output.parent.is_dir():
            parser.error("output parent must be an existing directory; create it explicitly first")

    case = CASES[case_id]
    print(f"paper={args.paper}; shared case={case_id}; numeric/trust scope={case.scope}; "
          f"exclusions={case.exclusions}; lanes={case.lanes}; samples={case.samples}; "
          f"geometry={dict(case.geometry or ())}", file=sys.stderr)
    from pllm.metrics import benchmark_operator

    runner_kwargs = {"lanes": case.lanes, "samples": case.samples}
    if case.geometry is not None:
        runner_kwargs["geometry"] = dict(case.geometry)
    report = benchmark_operator(case.factory(), **runner_kwargs)
    payload = report.to_json()
    if args.output is not None:
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(payload)
    print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
