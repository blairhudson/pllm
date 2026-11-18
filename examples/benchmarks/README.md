# Pipeline benchmark examples

## Bounded paper-related primitives

`paper_primitives.py` measures one fixed public-fixture primitive, not a full
model or paper reproduction. For full-model workloads, use the Experiment route
below; legacy/canonical paper scripts are separate and unchanged.

```bash
python examples/benchmarks/paper_primitives.py --list
mkdir -p target/primitive-benchmarks
python examples/benchmarks/paper_primitives.py --paper maverick --output target/primitive-benchmarks/maverick-new-run.json
```

`--list` and `--help` import no SDK. Future invocations explicitly reject inherited
`PLLM_HOST_SOURCE_CONFIG` (even empty) before SDK imports; never silently unset it.
Public fixtures require no Source owner or full-source prerequisite.
Selection and output preflight precede SDK
imports. The output parent must already exist; existing paths (including dangling
symlinks) are refused, and exclusive creation prevents race overwrites. Successful
stdout and optional output contain only the unchanged operator report JSON;
stderr names the selected paper, shared case, numeric/trust scope, and exclusions
before construction. There are no model, backend, memory, geometry, profile,
sample, or lane overrides. Every case uses three samples:

| Paper selector | Shared case / fixed bounds | Scope and exclusions |
| --- | --- | --- |
| `maverick` | `raa-i8`; 64×64, 8 lanes | Signed-i8 RAA algebra, asymmetric ownership; not FP8/BF16 or checkpoint inference; privacy/verifier uncertified. |
| `fusefss` | `rescale16-floor`; 16 bits, shift 7, floor, unfused prefix DPF, 64 lanes | Bounded in-process helper; not ring50 SiLU or full protocol. |
| `sigma` | `masked-wire-q12`; unfused, 64 lanes | Local CPU Q12 gated multiply adaptation; not LayerNorm or full GC. |
| `bumblebee` | `bfv-repacked-embedding`; vocabulary 256, mixed_4_3_3, pack_lwes, 64 lanes | BFV helper, party-local conversion, local dealer; not full OLT or paper protocol. |
| `cachemir` | `ckks-diagonal-reference`; 8×8, single rotation-key mode, 4 lanes | Shared approximate CKKS diagonal reference; no paper packing, refresh, or decoder. |
| `nexus` | Same `ckks-diagonal-reference` definition and factory | One selection, one measurement; not a separate paper-specific implementation. |
| `gkm` | `gkm-q11-linear-core`; size 8, 1 lane | Bounded public binary32 Q11 linear CORE fixture; default FULL/DIRECT sharing (not seeded), fixed_length_greedy; trusted publisher/local workers. No lookup, trained source, full decoder, real transport, or security qualification. |
| `puma` | `puma-ring-product`; explicit `primitive=ring_product`, 4 lanes | Raw ring-product subset; three collocated roles, fresh OS session/PRSS, trusted local dealer. Fixture operands are not claimed Q18-encoded; no Q18 rescaling, full PUMA, privacy/noncollusion, or real transport. |
| `thor` | `normalized-squaring-reference`; width 4, 1 lane | THOR-derived **CLEAR component-reference**, public `[-16,-2,0,16]`; **executed on fresh frozen artifact 93939**. Not HE, full THOR, source fidelity, security, or production activation; never aliases CKKS. |
| `rosetta` | `torus-lwe-identity-key-switch`; 4 lanes, 3 samples, no geometry | **NONSECURE toy**, IdentityKeySwitch-derived same-width 64→64, nIn=8, nOut=4, radix16, 8 high digits, uniform ±1 noise (not Gaussian); public messages 0..3 quarter-encoded. **Executed on fresh frozen artifact 93939**. Not source-exact HE3DB 64→32, PBS, HomComp, source parameters, profile security, or whole ROSETTA; never aliases BFV/CKKS. |

Ten source-defined labels cover nine shared cases. HE
cases need optional `pllm.run[he]` and its `_sealapi_cpp` backend; static listing
does not probe installed readiness. A false `tenseal_present` is not definitive
backend evidence. Existing missing-extra, backend, and admission exceptions
propagate; no automatic installation or replacement. Non-HE cases require no
optional HE backend initialization (Python encrypted adapter imports are allowed).
Ten paper labels map to nine benchmarked shared cases across **multiple frozen
artifacts**, not one uniform campaign. The ten-label mapping was source-reviewed
(93946), not evidence that all ten individual CLI selector commands executed:
NEXUS deliberately shares CacheMir's CKKS measurement and was not separately
rerun. The earlier eight labels/seven measured cases retain their previous
reports; THOR and ROSETTA add two executed component references on the fresh
93939 artifact. This does not qualify
ten papers, whole methods, source authorization, privacy/security, full wire,
full 64 MiB execution, RSS, or portable performance.

Historical evidence used a previously qualified frozen wheel/environment: a matching fresh
wheel passed 21 Native tests and 284 installed tests (including 49 Native tests).
That cut predates the Rust BF16 wrapper/unused-bridge changes; do not transfer its
qualification to later source. Its origins, exports, and HE import checks passed;
Native CORE hooks were unchanged.

Separate fresh cut: `dist/primitive-integration/93939/pllm_run-0.1.0a2-cp311-abi3-macosx_11_0_arm64.whl`
was release-built with Rust 1.85.1, offline/locked, one job, then installed with
`--no-deps`. Resolved `pllm` and `_native` origins were under
`target/puma-sdk-integration-env/lib/python3.13/site-packages`; environment used
Python 3.13.15, NumPy 2.5.3 and TenSEAL 0.3.17. Native25 passed separately
(2 polynomial, 2 torus, 7 GKM, 4 field, 10 PUMA). The fresh installed suite
collected exactly **448 tests: 448 passed in 2.80s, zero skips/xfails**.
Ordinary build custody and origins provide limited provenance, not binary
attestation; versions/origins alone do not establish artifact identity. These
scoped results do not qualify whole methods or later source changes.
Neither listing, help, nor frontend import probes installed exports/backends.
Missing-export exceptions propagate unchanged, without fallback.

The earlier wheel lacked the new
`polynomial_softmax_reference_preflight` / `polynomial_softmax_reference_benchmark`
and `torus_lwe_preflight` / `torus_lwe_fixture` hooks; the fresh matching wheel
supports both completed reports below. THOR's common v2 configuration/replay
fixes width 4, lane 1, samples 3;
non-None inputs and other geometry are refused before probe/oracle material.
Native evaluates the existing core (binary64 Horner, initial normalize, five
square/normalize rounds, binary32 cast); Decimal80 direct monomials and
`P(x/32)^32 / sum` provide an independent implementation oracle. Fixed absolute
tolerance is `2^-23`; three recorded samples checked 12 positions, all within
tolerance, not exact integers. Appendix C coefficients / Algorithm 3 motif only:
the CLEAR adaptation fixes delta1=1, delta2=32 and five exact-divide normalization
rounds, not paper tuning, HE reciprocal schedule, source fidelity or whole THOR.
Exact EXP-softmax approximation error stays descriptive, not a fidelity gate.

THOR logical allocation estimate separates 1.5625 MiB numeric/oracle/Python/report
allowances from a bounded 4 MiB streaming SDK-fingerprint allowance: combined
5.5625 MiB, **not** a physical cap, prepaid reservation, whole-wrapper 64 MiB proof,
or measured RSS. Code inventories, source-read chunks, return framing and report
serialization have fail-closed caps; loaded modules, static code and allocator/
library internals remain excluded. Deployment wire/RSS unknown; no keys/material.

ROSETTA's new benchmark-only `pllm.protocols.TorusLweIdentityKeySwitch()` has
canonical identity `pllm/torus-lwe-identity-key-switch/v1` and empty params. Common
dispatch fixes exact integer lanes=4/samples=3 (not bool); non-None inputs,
geometry (including `{}`), and extra options fail before Native probe/material.
Explicit `None` follows ordinary omission semantics, not a sentinel policy. Common
v2 replay requires an empty mapping geometry and normalizes it to `None` before
the existing dispatcher. No production numeric/runtime/provider/composition
executor is added. No Model or Source owner prerequisite applies to this fixture.

Each sample uses a fresh session and requests 31952 OS bytes, **not entropy
bits**. Its 38400-byte evaluation table is reusable across four messages; selected
row noise correlates outputs. Logical input/output payload is 448 bytes/session,
not wire bytes or RSS. Native JSON `decoded_matches` accumulates separately into
12 `exact_integer_outputs`; `phase_equalities` accumulates into 12 independent
`base_profile_exact_outputs`. These are different checks, not 24 decoded outputs.
The completed report records all 12 decoded matches and all 12 phase equalities.
Maximum centered phase error is **4163311656**, within **17179869249**
(`8 * 2^31 + 65`): noise is nonzero. `maximum_absolute_error=0` describes decoded
matches only, not zero phase error. Raw key payload is `[0, 38400]` bytes and
client entry/exit payload is 448 logical bytes, not wire measurements.
Switch time is `evaluation_seconds`; non-evaluation online tail (native phase
extraction + decode), calculated as `online_seconds - evaluation_seconds`.
Process CPU around native fixture plus aggregate parsing/validation is not
isolated native or independent-role CPU.

Logical allocation includes the **whole 211036-byte Core estimate**, not the
71772-byte subtotal, plus Native's actual embedded-source workspace, separate
4 MiB bounded SDK fingerprint workspace, and 256 KiB aggregate/report-overlap
allowance. Four input-error bytes fit the existing 4096-byte Core scratch
allowance; no Core edit. Ceiling checks include both Python allowances and must
stay below 64 MiB. This is a logical estimate, not financial reservation, hard
RSS, or proof that the full wrapper fits 64 MiB. The completed ROSETTA report's
`protocol_allocation_estimate_bytes` is **4790852** logical bytes.

Common streaming SDK fingerprints cover installed `.py`/`.pyi`, including real
declaration, discovery, runner, and source closure; **SOURCE-ONLY**, not Native
binary identity. Native's existing digest binds actual embedded Core/helper and
Cargo.lock sources only. Neither digest proves authentication, profile adoption,
or security. Fresh-wheel custody/origin checks above are separate, limited
provenance; no binary hasher is added. Report framing remains bounded.
The actual Core9 pass (9 passed, 0 failed, 0 ignored, 1036 filtered) qualifies
only its scoped Core cut, not bindings/Python by itself. Native25 and installed
448-test evidence are separate cuts; none imply full-method qualification.

GKM and PUMA factories have empty constructor arguments. GKM retains component
defaults FULL/DIRECT sharing and fixed_length_greedy generation; its stored
parameters omit capacity/execution even though `get_params` synthesizes
capsule/None. No capacity/execution override or caller input is supplied. PUMA's
explicit benchmark geometry selects the raw ring product; the component's old
unsupported default is not silently changed.

Observed frontend results across multiple frozen artifacts, three samples per
case; different fixtures/methods must not be cross-ranked:

| Shared case | Checked positions / result |
| --- | --- |
| Maverick | 1,536 encoded positions, exact |
| FuseFSS | 384 encoded-profile positions, exact (not a zero-float reference) |
| SIGMA | 192 encoded-profile positions, exact |
| BumbleBee | 192 positions, exact |
| CacheMir/NEXUS shared CKKS | 96 positions; tolerance 0.0002, maximum error 2.584e-7 |
| GKM | 24 signed-i64 and binary32 positions, zero errors |
| PUMA | 12 ring outputs, zero errors |
| THOR CLEAR reference | 12 checked / 12 within tolerance; maximum independent Decimal80 polynomial-profile error 8.540921213776623e-09 ≤ `2^-23` = 1.1920928955078125e-07. EXP-softmax maximum 8.555861253420197e-09 / mean 2.142699910788981e-09 are descriptive only, not the implementation gate. Logical allocation estimate 5832704 bytes (5.5625 MiB), not RSS. |
| ROSETTA NONSECURE toy | 12 decoded matches plus 12 independent phase equalities; maximum centered phase error 4163311656 ≤ 17179869249, nonzero noise. Logical allocation estimate 4790852 bytes, not RSS. |

Earlier reports: `target/primitive-benchmarks/*-frontend-93311.json`, including
`ckks-shared-frontend-93311.json`. New GKM/PUMA reports:
`target/primitive-benchmarks/{gkm,puma}-frontend-93848.json`. CacheMir/NEXUS share
one measured case, not independent paper implementations.

New completed reports: `target/primitive-benchmarks/thor-frontend-93939.json`
(`method=polynomial-softmax-clear-normalized-squaring-reference`) and
`target/primitive-benchmarks/rosetta-frontend-93939.json`
(`method=toy-torus-lwe-identity-key-switch`). Each records three requested and
three actual samples, with 12 checked outputs; THOR fixes width 4/lane 1,
ROSETTA fixes four lanes/empty replay geometry. Source plans one preflight,
three fixture calls and zero warmups per invocation; these call counts are
source-planned, **not an observed call trace**. Both reports retain
`full_wire_bytes=null`, `peak_memory_bytes=null`, `privacy_reviewed=false` and
`whole_model_executable=false`: bounded in-process component references, not
full 64 MiB fit/payment, deployment transport, whole-paper, privacy/security or
trained-model-quality evidence.

All 39 earlier frontend stub tests passed on that previous definition; these are
not real HE execution. All 45 current frontend cases now passed as a subset of
the fresh 448-test cut; they remain stub frontend contracts, not HE execution.
The earlier two-case
missing-export-style `AttributeError` test checks stub exception identity and no
output publication, not installed missing-export behavior. Preflight with absent
`PLLM_HOST_SOURCE_CONFIG` passed before SDK imports.

Source-definition census: frontend 13 test definitions / 45 cases;
`test_torus_lwe.py` 11 definitions / 37 cases (10 source-closure dependencies);
`test_primitive_integration.py` 27 definitions / 110 cases, including 5 new
definitions / 12 cases. Actual fresh collection/pass counts across the eight
suite files were **110 / 59 / 58 / 69 / 58 / 37 / 12 / 45**, totaling 448.
Direct source count before the torus digest refactor was 9 definitions / 31 cases,
not the proposed 32; historical source-only counts are not the new execution evidence.

Using the qualified frozen environment, run ordinary foreground commands
separately. Set a 600-second timeout in the command executor, not a custom guard
wrapper. Create the parent explicitly; choose fresh, nonexistent output paths:

```bash
mkdir -p target/primitive-benchmarks
target/puma-sdk-integration-env/bin/python examples/benchmarks/paper_primitives.py --paper gkm --output target/primitive-benchmarks/gkm-new-run.json
target/puma-sdk-integration-env/bin/python examples/benchmarks/paper_primitives.py --paper puma --output target/primitive-benchmarks/puma-new-run.json
```

The commands below are examples for **future separately authorized reruns** using
a matching qualified environment, a 600-second command-executor timeout and fresh
paths. They do not overwrite the completed reports or grant further Native work:

```bash
python examples/benchmarks/paper_primitives.py --paper thor --output target/primitive-benchmarks/thor-future-fresh.json
python examples/benchmarks/paper_primitives.py --paper rosetta --output target/primitive-benchmarks/rosetta-future-fresh.json
```

Keep ordinary results under ignored `target/`; no receipts, copied sources, or
source archives. Full-source integration/review is separate, not a prerequisite
for this bounded shared-primitive execution.

## Full-model Experiment route

Each YAML file defines one PLLM `Experiment`, containing one immutable `Pipeline`.
Compare candidates under the same workload with:

```bash
pllm benchmark run \
  --experiment examples/benchmarks/qwen-prepared-cpu-1.yaml \
  --experiment examples/benchmarks/qwen-prepared-cpu-4.yaml \
  --prompt "Explain private inference in one sentence." \
  --max-output-tokens 16 \
  --warmups 1 \
  --repetitions 3 \
  --output comparison.json \
  --save-best examples/benchmarks/top-performers/qwen-prepared.json \
  --force
```

The runner ranks candidates only when every measured run has the same model
fingerprint, input-token count, output-token count, token cap, and warm state.
`--save-best` writes the lowest-median-full-latency Experiment in canonical JSON.

The same candidate can be defined with the public Python SDK. Python targets are
explicit objects in `path.py:object` form and require opt-in because importing the
module executes local code:

```bash
pllm benchmark run \
  --experiment examples/benchmarks/qwen_prepared.py:cpu_4 \
  --trust-python \
  --prompt "Explain private inference in one sentence." \
  --max-output-tokens 16 \
  --warmups 1 \
  --repetitions 3 \
  --output benchmark.json
```

Compare both SDK-defined objects by repeating `--experiment` with
`qwen_prepared.py:cpu_1` and `qwen_prepared.py:cpu_4`.

Its `prepared_cpu(model, threads=...)` function is reusable across model IDs.
The named `Experiment` objects can also configure either provider role:

```bash
pllm serve inference \
  --experiment examples/benchmarks/qwen_prepared.py:cpu_4 \
  --trust-python \
  --host 127.0.0.1 \
  --port 8000
```

Use the same target with `pllm serve preparation` and that role's endpoint and
credentials. The Experiment binds the model and CPU threads; serve arguments
continue to own role networking and authentication.

The checked-in Qwen winner is the four-thread prepared pipeline. In its matched
single-host loopback run it reached median full latency of 5.229 seconds versus
7.886 seconds for one thread. This is local diagnostic evidence, not a portable
performance or security claim; rerun the candidates on each target system.

## Incremental network choices

`incremental_network.py` exports prepared prewarming, request-sized inventory,
one/two client layers, client attention, zlib and shared-prefix combinations as
ordinary immutable SDK `Experiment` objects. `conversation_contexts.json` is a
public fixed sequence of complete growing contexts. Preview:

```bash
uv run --no-sync pllm benchmark run --experiment examples/benchmarks/incremental_network.py:request_sized --experiment examples/benchmarks/incremental_network.py:attention_shared_prefix --trust-python --prompt-sequence-file examples/benchmarks/conversation_contexts.json --max-output-tokens 8 --warmups 0 --repetitions 1 --dry-run
```

Remove `--dry-run` to measure. Add other exported candidates with `--experiment`.
For single fresh prompts, omit the sequence file; measure eight and 32 output
tokens in separate cold/warm cohorts. Policies live in Pipeline `inventory` and
`delivery` slots; CLI flags remain available when a Pipeline does not bind them.

Use summed sequence bytes and setup-inclusive totals alongside per-run latency.
Client attention retains 87.69% of Qwen body linear MACs remotely but adds client
weights and a native snapshot; compression only affects cold delivery. Cache
reuse changes access patterns and benefits shared histories, not arbitrary new
prompts. Full wire, peak RAM, persistent disk and representative task quality
remain separate measurements.
