# Maverick: full-width RAA reference and admission gates

PLLM independently implements a bounded, in-process version of Maverick's
Protocol 3 algebra. The public code construction follows Appendix B; fresh
private sparse vectors follow the exact fixed-weight distribution in Appendix A.
This is a **component reference**. Its code-distance and dual-LPN assumptions
remain uncertified, so it cannot be selected by an SDK Experiment or ranked as
private Qwen inference. The separately installed
`pllm.protocols.MaverickDelegatedLinear` exposes the bounded algebra through
`benchmark_operator` and configuration replay, with those limits intact.

Source: [Maverick v1](https://arxiv.org/abs/2609.10264v1), Sections 5.2, 6, 7.1
and Appendices A/B. The pinned PDF hash is
`c9570fdeb51a26f9d707bcc7bf485f2001e7d3e15ebdf34815123935a1e8e2a0`.
No upstream implementation is built, linked or vendored.

## Implemented contract

For a public signed-i8 matrix `M` with output/input dimensions `m,n`:

1. Two separately seeded, public rate-1/8 RAA codes produce `P = M Gx` and
   `Q = Gy^T M` over BabyBear, `q = 2,013,265,921`.
2. The client samples a fresh sparse `e` with uniformly chosen distinct positions
   and independent uniform nonzero field coefficients using operating-system
   randomness. It forms `x + Gx e` and retains `P e` locally.
3. The evaluator receives only the masked input and uses the existing native
   modular matrix kernel. The reference has no provider transport.
4. After the complete claimed response is fixed, the client samples two secret
   weight-41 verification challenges. Both checks run before a combined decision.
   A passing reference check permits subtracting the correction and recovering
   the exact centered signed integer result.

The native query handle is non-cloneable and consumed on every finish path,
including malformed responses and wrong matrix/code bindings. Cancellation drops
and zeroizes retained correction material. Private sparse vectors and transpose
scratch are also zeroized. At most eight queries can remain live; at most 65,536
issuance attempts belong to one reference object. This is Rust ownership, not an
authenticated distributed replay protocol or a process-wide security budget.

Dimensions are bounded at 16,384. Preprocessing admits the combined `P`, `Q`,
public-code payload and maximum live-query payload under 256 MiB before allocating
either code or matrix. Caller weights, temporary work, allocator overhead and OS
cache are separate. The reproduction driver additionally requires 1 GiB safe
headroom beyond the ordinary host reserve and monitors pressure and swap growth.

## Source/security findings

- **Full code distance remains unknown.** Appendix B's quoted finite-field
  failure estimate specifies `q > 2^31`; the paper's Section 7.1 and this reference
  use BabyBear, which is smaller. That particular statement cannot directly
  certify this instantiation. This is a missing applicability argument, not a
  demonstrated attack on Maverick.
- **Privacy parameters are conditional.** Equation (1) gives a linear-test
  heuristic using a target relative distance of one half. It is not a complete
  concrete-security analysis against every attack or a measured privacy result.
- **Code generation differs in representation.** Public SHA-256 seeds expand
  permutations/scales, with separate privacy and verification domains. No
  certificate connects this seeded ensemble to the cited uniform-code bound.
- **Verification parameters differ conservatively.** The paper's evaluation uses
  sparsity 31 with two checks. This reference retains sparsity 41 and two checks.
  Neither choice removes the missing distance/failure bound. Successful corruption
  tests are evidence of rejection behavior, not a soundness proof.
- **The integer boundary is narrower than a decoder.** Signed-i8 matrix products
  fit the centered field at every admitted width. There is no imported checkpoint
  value, bias, activation-scale, logit, KV or generation-quality comparison.
- **Batch verification is separate.** Protocol 2 adds another challenge/response
  round and an auxiliary encoded matrix. Neither its state nor transport is
  included in this direct Protocol 3 reference.

## Replay and evidence

```sh
uv run python -m benchmarks.research.maverick_reference \
  --output docs/evidence/research-maverick-reference-reproduction.json
cargo test -p pllm-core
```

The Python driver resolves the pinned Qwen2.5-0.5B source configuration, lowers
the ordinary compiled schedule, and derives every distinct remote stage shape.
It runs each admissible shape in a fresh native process using synthetic public
weights and eight signed-i8 queries. Shape failures are retained before any
weight allocation. The evidence records source hashes, full observations,
preprocessing payload, mask/check time, evaluator time and a one-thread clear
SIMD control. Times are isolated elapsed time, not full-response aggregate CPU
or 100/40 WAN measurements. Raw field input/output sizes are counts, not measured
network traffic. No reference point is inserted into the decoder frontier.

Evidence: `docs/evidence/research-maverick-reference-qwen25.json`.
Native implementation: `crates/pllm-core/src/coded_delegation_reference.rs`.
Replay configuration: `benchmarks/research/maverick_reference.py`.

### Recorded Qwen2.5-shaped screen

Each shape occurs in 24 compiler stages. The first two admitted shapes cover
48/96 stages; both MLP shapes reject before allocation. These are public synthetic
matrices at checkpoint-derived dimensions, not checkpoint numeric measurements.

| Output × input | P+Q MB | Reference outcome | Client ms/query | Evaluator ms/query | Clear SIMD ms/query |
| --- | ---: | --- | ---: | ---: | ---: |
| 896 × 896 | 51.38 | Exact outputs; changed replies reject | 1.188 | 0.064 | 0.031 |
| 1152 × 896 | 66.06 | Exact outputs; changed replies reject | 1.398 | 0.083 | 0.038 |
| 896 × 4864 | 278.92 | Over 256 MiB combined-payload bound | — | — | — |
| 9728 × 896 | 557.84 | Over 256 MiB combined-payload bound | — | — | — |

The admitted cases check 16,384 output values and six changed replies in total.
Their public code payload brings persistent client storage to 51.72/66.45 MB;
initial preprocessing takes 0.140/0.132 seconds. Client issuance plus checking
costs 38.7×/36.5× the corresponding clear matvec in these eight-query medians.
Each field reply/request pair counts 7,168/8,192 raw bytes, before framing.
Observed new swap is zero. These measurements expose costs of this independent,
untuned reference; they do not reproduce the paper's hardware or implementation.

## Installed SDK cohort

`benchmarks/research/coded_delegation.py` repeats this standard-mode algebra
through the installed component boundary with a separate Python signed-integer
oracle. Its Qwen dimensions come from the same pinned compiler configuration;
weight and input values remain synthetic. Nine fresh processes check **50,688**
outputs, covering a 64-by-64 control and the two admitted full-width shapes.
The other 48 MLP stages reject before weight import or preprocessing. No new
swap growth was observed. These are new observations, not replacements for the
historical native timings above.

| Output × input | Persistent client MB | Setup ms | Mask issuance ms / 8 queries | Evaluation ms / 8 queries | Checking ms / 8 queries | Clear SIMD ms / 8 queries |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 896 × 896 | 51.72 | 204.58 | 19.07 | 1.008 | 3.908 | 0.490 |
| 1152 × 896 | 66.45 | 262.43 | 25.28 | 1.324 | 4.320 | 0.643 |

Each entry is the median of three fresh processes. Public setup is paid once
per sample, mask issuance is input-dependent, and reported online time sums
evaluation and verification. Complete query latency must include issuance;
component medians need not sum to the median of combined timings. The clear
control uses the same weights and inputs. These local elapsed timings exclude
Python's independent oracle, transport, import, distribution and complete responses.

Public `P`, `Q` and code payload remain client-owned; evaluator i8 weights are
separate. Generic key fields count the total one-use query payload across serial
queries, with only one query live. Raw field request/reply estimates remain
separate from measured peer frames. The SDK's 256 MiB admission additionally
prices native weight/input/output copies and conservative scratch, and bounds
matrix products at `2^26` elements per sample. Python allocations, allocator
overhead and process peak memory remain unknown. All handles retire inside the
GIL-released native call.

Replay with `python -m benchmarks.research.coded_delegation --output NEW.json`;
the installed-wheel example is `examples/benchmarks/coded_delegation.py`.
New evidence: `docs/evidence/research-coded-delegation-cost.json` and
`docs/evidence/research-coded-delegation-sdk.json`.

## Compiler publication inventory

`pllm_compiler::delegation_publication_inventory` adds metadata-only binding to
the shared immutable decoder matrix inventory. It checks the supplied semantic
plan before hashing, requires exact ordered source-artifact coverage, retains
every full-head row and declared bias, and records unimplemented local semantics
instead of substituting the existing W8A8 runtime. Grouping uses semantic source
roles, not model-family names or parsed tensor paths. Legacy runtime-schedule
digests remain unchanged.

Explicit two-matrix batch slots use the existing native allocation planner;
geometry, arithmetic work and independent resident-capsule costs can reject
before tensor reads. Passing those checks still returns the **M-N blocked**
status: the source FP8/scaling, activation, BF16, bias and state equations are
not an approved executable numeric profile. Source and publication digests are
declarations, not checkpoint authentication. No preprocessing, secret issuance,
worker transport, trained execution or security qualification occurs here.

Fifteen native compiler regressions cover exact coverage, substitutions, bounded
replacement-plan rejection, ordered bindings, full-head preservation, native
allocation prices and legacy digest stability. They are correctness checks, not
serving measurements. Tests live in
`crates/pllm-compiler/src/delegation_publication_inventory/tests.rs`.

## Sealed D32 prefill prefix

The generated bias-free fixture exercises eight prefill positions with sealed
E4M3FN weights and 128×128 block scales. The source catalog describes seven
body projections (72 full 64×64 tiles). The verified prefix covers the first
RMSNorm, Q/K/V projections, and distinct Q/K head RMSNorms. Q uses 16 tiles;
K and V use eight each. One request admits the combined budget and consumes
128 Protocol 2 pairs (256 claims) under one attempt horizon. All 4,096 BF16
output words matched an independent oracle. Faults in either reply stage of
the final pair withheld the entire prefix. This is serial verification with
atomic release; original replies across all pairs are not fixed before the
first challenge.

The fixture binds the sealed Q/K rotary descriptors and position edges to a
pinned D32 coefficient table. The score adapter then checks the sealed K
initialize and visible-prefix edges, the two-query-heads-per-KV-head mapping,
head width 128, and the causal mask's position edge. It admits scratch and
work before issuance, including 16 calls to the existing BF16 score row
kernel. All 72 visible BF16 scores (9,216 ordered products) matched the
independent `dot32` oracle with `RN32(1/sqrt(128)) = 0x3db504f3`. Future keys
are excluded; scores and K remain private to the fixture. Late verified
reply or score failures release no score output.

The generated fixture continues through exact D32 softmax and weighted values.
It binds the original softmax axis, weighted-value edges and GQA, and the V
reshape, initialize, state output and visible-prefix edges. The score transition
moves the same verified V backing into the context computation. Scratch and
full lifecycle work are admitted before any Q/K/V pair is issued. All 72 visible
probability words and the digest of all 2,048 BF16 context words match the
independent oracle. Late softmax, context and final Q/K/V reply faults withhold
context and retire private state. No attention state is exported.

The separate singleton O diagnostic still refuses before issuance: at position
zero each head's context equals the first V row, and the independent
absolute-product bound of 2,617,797,760 exceeds the unchanged 1,006,632,960
no-wrap ceiling. The diagnostic releases no context, KV or residual. Trained
Qwen and complete-layer execution remain unqualified.

The generated source also has an exact counterexample to an all-token O
no-wrap certificate. With public token 0 at position 0, both heads read the same
singleton V row. At O row 130, all four signed 64-column partials fit, but their
sum is −1,081,494,112, outside the centered field range. Lifting the final
BabyBear residue gives +931,771,809 (BF16 `0x465e`); the direct wide sum rounds to
BF16 `0xc681`. Later tokens cannot change this causal position. Per-tile bounds
therefore cannot certify the existing full-row interpretation for this source.

Focused regressions live in `crates/pllm-compiler/src/verified_source/`:
`maverick_projection_tests.rs`, `maverick_qkv_tests.rs`, `maverick_rotary_tests.rs`,
and `maverick_scores_tests.rs`. Regenerate the independent bits with
`python -m benchmarks.research.maverick_rotary_fixture_oracle`.

## Next promotion gate

Establish a concrete code-distance/failure certificate and reviewed dual-LPN
parameters for the actual field and seeded code ensemble. A storage design must
also overcome the existing 22.90 GB `P+Q` lower bound for the 96 Qwen2.5 remote
stages. That bound already excludes batch auxiliaries and distribution.
Only then can authenticated role transport, full checkpoint parity and matched
private/verifiable response measurements justify an executable method.
