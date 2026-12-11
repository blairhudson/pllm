# Ten-method coverage audit

Audit date: 17 October 2026. Literature cutoff: 16 October 2026.
The selection is the ten methods in [FRAMEWORK-REWRITE-PLAN.md](FRAMEWORK-REWRITE-PLAN.md), in its original order.
This audit uses primary papers, installed source bytes, registry declarations, and existing evidence.
It adds no execution measurements.

**Later implementation follow-up.** The table below retains its inspected build
and historical scope. GKM subsequently gained a bounded native full/seeded decoder,
checkpoint bounds, installed-wheel conformance and a bounded ordinary two-worker
SDK/gateway/CLI/benchmark composition; see
[the SDK reference](../docs/research/gkm-sdk-reference.md) and
[current implementation status](IMPLEMENTATION-STATUS.md). A subsequent
[source-present full-checkpoint response](artifacts/gkm-sdk/qwen-response.md)
passes fresh admission and completes four input tokens plus two verified outputs.
A later [ordinary CLI quality smoke](artifacts/gkm-sdk/quality-smoke.json) matches
3/3 Qwen prefill and 9/9 same-token decode reference selections through both GKM
workers. These close several primitive, decoder, serving-integration and bounded
numerical-check gaps. Broader quality, workload/state qualification and
matched complete-system comparison remain open. The qualified ten-method count
remains zero. The documentary status below must not erase this later progress
or promote it to a serving rank.

The later explicit GKM seeded profile also runs ordinary two-worker SDK/gateway
requests and accepted-only response-state auditing. Generated source/oracle checks
cover both sharing choices. Its first six-cell pinned-Qwen comparison is
[host-memory blocked](../docs/evidence/gkm-sharing-qwen-blocked.json), so this
integration does not qualify checkpoint parity or a serving rank.

A subsequent streamed single-window ownership retry passes independent complete
pinned-Qwen state checks in both sharing profiles at four input tokens plus two
outputs, with zero observed swap growth. Complete logits, active KV, history and
selections agree; see the [SDK reference](../docs/research/gkm-sdk-reference.md).
The separate [six-client sharing screen](../docs/research/gkm-sharing-reference.md)
preserves accepted state and observes zero swap growth. Seeded TCP streams fall
8.39%, with essentially unchanged client RSS. This initial 4+2 ablation supplies
bounded profile costs, not broader quality, source-style prefill batching or a
qualified ten-method comparison row.

PUMA subsequently gained the bounded ordinary `PumaThreePartyCpu` composition:
native semantic compilation, three authenticated worker processes, private
full-prefix feedback, SDK/gateway execution and standard response benchmarks.
Generated decoder controls and bounded primitive oracles are covered in the
[PUMA reference](../docs/research/puma-truncation-reference.md#bounded-sdk-composition).
The shared full-Qwen workload remains outside its admitted envelope. Full-model
numeric/quality qualification and matched performance remain open; the historical
table below and zero-qualified-method count retain their original scope.

The separate [PUMA-inspired prepared experiment](artifacts/framework-study/README.md#puma-inspired-clipped-softmax-on-prepared-pllm)
completed a trained SmolLM2 32+2 request using PUMA's clipped softmax
approximation in PLLM's client-owned FP32 attention. It measures an operator
adaptation in a full response; the three-worker PUMA composition is still
unqualified on trained checkpoints.

FuseFSS subsequently gained the bounded `FuseFssSourceCpu` composition with a
separate offline dealer, two online share holders and ordinary SDK/gateway/CLI
execution. Five generated decoders match 918 complete semantic observations;
standard generated-source benchmarks cover both approved numeric profiles. See
[the SDK reference](../docs/research/fusefss-sdk-reference.md). Request-long
replay/tape limits and complete-checkpoint admission still block trained-model
qualification; these results do not fill a complete-system ranking cell.

**The requested ten-system ranking is not currently supported.**
All ten selected methods have runnable adaptations at the scopes above.
None has a qualified, complete PLLM reimplementation under the proposed common comparison contract.
Some SIGMA-derived components occur in complete PLLM responses, but those responses do not reproduce SIGMA.
Gupta–Katz–Miers has related executable primitives and a source-qualified integration specification, but no admitted complete comparator.
PUMA, CacheMir, and ROSETTA have runnable adaptations with narrower backend or workload scopes than their sources.

An absent implementation is an unresolved coverage result, not a measured failure.
A failed adaptation does not establish failure of its source system.
All ten methods therefore retain an unresolved serving rank and unresolved client-tier eligibility.
Slalom, SmoothQuant, and easier operator studies do not replace the selected methods.

## Current trained-execution round — 26 October 2026

All ten Astra reviews are complete. This section updates execution coverage, not
the 17 October audit, table, or measured claims below. Latest scoped commits are
`2ff454b` (shared-owner THOR/NEXUS/ROSETTA Rust references) and `4ac1cfb` (Python
experiment). Passing component tests and strict lib/tests Clippy were run on the
stated **dirty working baseline**, not isolated committed HEAD. They do not
qualify unfinished drafts, trained execution, or whole-method security.
**Zero of ten methods qualifies for a public complete-system ranking; serving
ranks and client-tier eligibility remain unresolved.** No whole-method security
claim follows from source recovery, approval, primitives, or generated fixtures.

The ordinary SDK completion target is checkpoint → actual source-bound prepared
tokens → import/lowering → protected body/head → required state/feedback (or
BERT classification) → accepted output → ordinary `Experiment` report.
Source descriptors, bookkeeping and generated correctness controls alone do not
complete this chain. The table names the first executable gap, not merely the
next approval. Factory paths are relative to the repository root.

**Source-only prerequisite status:** The historical canonical native-command slot remains **HOLD**
and lifecycle-41 cleanup **UNKNOWN** under the linked
[policy](../docs/plans/raw-check-prepayment-contract.md). The later PUMA metadata candidate
and the combined current source tree remain execution-unqualified. This does not negate
the separately tested pre-candidate GKM CPU cohort below. Historical retained-control
custody is separate from the ordinary direct Cargo/uv/Maturin workflow. Independent Astra
production and regression source reviews approve the uncommitted shared GKM/FSS/
replicated `_Peers`/`_IOOwner` shell-before-start repair in
[`delegated_transport.py`](../python/pllm/runtime/delegated_transport.py): it
retains failed/ambiguous shells under the original reservation and preserves the
construction error. The original [construction-custody regression cohort](../tests/test_transport_construction_custody.py)
has 11 authored test functions / 29 static cases. The file now has 12 functions /
38 static cases: the additional constructor-only FSS test,
[`test_fss_post_start_constructor_preserves_primary_and_original_custody`](../tests/test_transport_construction_custody.py#L665),
adds nine cases (`ValueError` / `KeyboardInterrupt` / `SystemExit` × successful
cleanup / peer-close failure / peer-close plus handoff failure). All 38 remain
**UNRUN**. Independent source review only clears the
[`fss_transport.py` constructor-error precedence repair](../python/pllm/runtime/fss_transport.py#L492)
and these regression sources, not runtime behavior. Independent Astra63 source
review clears **only the narrow direct `CompactPublisher::seal` guard**:
[`compact_publisher.rs:538–545`](../crates/pllm-compiler/src/replicated_decoder/source/compact_publisher.rs#L538)
checks readiness, non-Collecting stage and missing payload before stage extraction,
without changing the resident owner. The genuine generated-fixture
[`repeated-seal regression:368–403`](../crates/pllm-compiler/src/replicated_decoder/source/compact_publisher_tests.rs#L368)
asserts unchanged owner/program/payload/directory identities and exact original-budget
charges. Static authored totals are **21 Rust tests / 47 Python test functions**
(prior 20 Rust plus this one); all remain **UNRUN**. The missing-payload guard
branch has no dedicated new regression. Parent independently verified SHA-256
`3511a31416a0085a4f46983a988c28786d3172e07f0395cbbf224e4858a4298f`
for the guard source and
`5ec00a720cf01f538ac296c022e34d194afff563ea88162825f44d840e690a9d`
for its Rust regression module; scoped whitespace was clean. This clears neither
the outer `Publisher` error path nor full seal, unwind or cleanup behavior.

Compact directory identity and consuming seal/lowering/unwind repair remain
**OPEN**: independent Astra19 found identity replacement could report wrong
success and consuming seal could lose payload/charges. The older directory-only
Drop helper proves a weaker directory-charge oracle, not full failed-payload
retention. User 73539's compact-directory **fail-closed design and quotation only**
approval remains unchanged, without stronger parent-mutation trust or directory
implementation permission. User 73582 explicitly extends prerequisite approval
to **private shared-allocation and `original_source` lowering/model-construction
source repair and regression authoring if necessary**, contingent on a complete
resource/owner/failure/lifetime inventory and independent design review **before
implementation**. Existing consuming APIs, error precedence/destruction order,
original ledgers, attempts and caps remain unchanged. Fallible work must borrow
resident ownership; partial owners and split guards must be retained immediately;
interruption must make Entering terminal, with failure burn independent of Drop.
Astra40/Astra53 complete inventory, full retained seal/model construction, and typed-config factory remain **OPEN**; bounded prerequisites have advanced:

- [Shared allocation](../crates/pllm-garble/src/shared_allocation.rs): split source/oracle cleared, **11 unit + 3 compile-fail UNRUN**; typed resident admission source/oracle cleared, **16 unit + 3 additional compile-fail UNRUN**.
- [BlockScan resident finish](../crates/pllm-compiler/src/replicated_decoder/source_norms.rs): source/oracle cleared, **13 tests UNRUN**; no charge/backing-identity or full-funding claim.
- [Native resident Builder](../crates/pllm-core/src/puma/tensor_resident_builder.rs): production and updated regression-oracle sources cleared, **20 tests UNRUN**. Scope covers simple public Builder operations, not all native constructors, end-to-end integration, or guard custody.
- [Resident parameter custody](../crates/pllm-core/src/puma/tensor_resident_parameters.rs): production and repaired regression-oracle sources separately cleared, including the public-export/nameability repair; **23 unit tests + 1 gamma compile-fail example + 1 positive nameability doctest, ALL UNRUN**. Original full/tail rotary backing is retained across binding, pricing, admission and build failure; RMS gamma remains borrowed. This is parameter-only source API clearance, not execution qualification, initial-acquisition/native-construction-local/full-result/workspace/whole-model custody or integration, funding, cleanup or **HOLD** clearance. Other cohort counts and the historical lifecycle count of 29 remain separate.
- [Post-recipe rotary finalization custody](../crates/pllm-core/src/puma/tensor_resident_parameters.rs#L127): independent Astra production and all [10 new regression-oracle sources](../crates/pllm-core/src/puma/tensor_rotary_finish_regressions.rs) are **SOURCE-CLEAR; all 10 tests UNRUN**. Only after recipe success, the actual Builder and both affine tables are installed in resident storage before finish; full output is installed before tail construction. Finish error/unwind retains owners, and burn-before-refusal is preserved. This clears only the post-recipe finish cut, not earlier geometry/preparation, pending second-table acquisition, all native construction locals, whole-attempt custody, abort/OOM or retirement; these remain **OPEN**. Added inline full/tail finish-slot layout, prepayment and temporary/result overlap remain **UNFUNDED** composition blockers. Source clearance is not compile/runtime qualification or independent numerical, digest, instruction-order or PRSS proof; legacy shared-helper comparisons are not independent numerical proof. The 23 parameter tests, 20 Builder tests, doctest counts and historical 29 remain separate and unchanged; no funding, cleanup or **HOLD** clearance follows.

- [PUMA retirement diagnostics](../crates/pllm-compiler/src/replicated_decoder/compact_lowering.rs): `lower_next` snapshots attempted operation before inner lowering; outer retirement Err retains correct `FailureSite` without cursor rollback. [Regressions](../crates/pllm-compiler/src/replicated_decoder/compact_norm_tests.rs): expanded existing repeat/retirement/unwind **8-case matrix + 1 new exhausted-sequence test**; independently **SOURCE-CLEAR, ALL UNRUN**. Non-request fixtures prove neither funding/custody nor full runtime; original counters/caps/numerics/custody unchanged. Original root-entry funding remains unproved.
- [Failed-retirement ACTUAL-ASGI cohort](../tests/test_delegated_worker_failed_retirement_custody.py): **2 functions / 4 static cases**, backend-exit RuntimeError/KeyboardInterrupt/SystemExit and native-abort RuntimeError; independently **SOURCE-CLEAR, ALL UNRUN**. Checks send versus app-return lease timing, first-attempt owner-locked backend exit, sticky 409 preserving original token/owner/charge, and no retry, refund, body consumption, source loading or native dispatch. No production worker changes; existing HTTP-success cohort unchanged. New counts remain separate from historical totals/other cohorts. Neither cut grants matched-wheel/runtime/security/funding/cleanup or **HOLD** clearance.
- [Shared D61 conditional reciprocal leaf](/crates/pllm-core/src/integer_bounds.rs): static math and resource reviews **SOURCE-PASS**; [7 Rust test functions AUTHORED/UNRUN](/crates/pllm-core/src/integer_bounds/reciprocal_tests.rs), including 2,268 tiny-integer oracle cases, not 2,268 pytest nodes. Reference `f<=127, m<=8` are not evaluated settings. External premises, pre-funded entry, full original backing and caller admission remain unproved; no refresh, tolerance, HE route, profile/backend or whole-method qualification follows. Counts remain **1/10 trained, 0/10 qualified**; caps and **HOLD** unchanged.

- [Shared fixed-error selection and dense preflight](../docs/plans/raw-check-prepayment-contract.md#fixed-core-independent-source-review-status): independent Astra production34 and repaired oracle50 reviews are **SOURCE-CLEAR** for this prerequisite only; **18 new unit tests, 0 doctests, ALL UNRUN**, no compiler/runtime proof. Controller/capture, custody and funding remain **OPEN**; cleanup **UNKNOWN** and **HOLD** unchanged.

These bounded source clearances establish neither complete custody nor funding or launch readiness.
No execution, funding, directory implementation, recovery or cleanup clearance
follows; historical slot **HOLD** and cleanup **UNKNOWN** remain unchanged.
GKM/FSS/expanded native-constructor audits found local-owner unwind paths, not a
qualified opaque-constructor leak finding. No blanket opaque-constructor leak
claim follows; neither source review nor this status correction qualifies
historical cleanup or confers launch, recovery, or new design approval.

| Method | Actual entry point and current status | First executable gap / distinct approval gates |
| --- | --- | --- |
| GKM | `examples/papers/gkm.py:experiment` / `seeded`, `compiled_gkm_v1`; existing complete ordinary two-worker SDK/benchmark chain. `examples/papers/gkm_quality.py:experiment` / `seeded` configures paired quality. | The frozen pre-candidate matching-wheel CPU cohort passed **576 generated checks, zero skips** (368 source/native, 92 decoder-state, 88 SDK, 28 interfaces). All 48 genuine two-PID full/seeded SDK state cases complete; prepared prompts, native batch calls and request-end acceptance are exercised. The earlier 18 October installed-native mismatch remains historical. This establishes neither resource fit nor authorization for the **unrun** twelve-prompt FP32 diagnostic. The November 7 trained 14-input/2-output check is already complete and was not rerun; historical 4+2 full/seeded Q11 checks and three-prompt FP32 smoke remain bounded. Broader quality and publication qualification are separate; this is not a garbling/security hold. |
| Maverick | `MaverickDelegatedLinear` and bounded batch primitives; no complete method SDK factory. | Implement source-bound fixed-eight protected continuation, including client-local nonlinear operations and original-dot window lifecycle with Protocol 2 trust. M-X/M-D adoption, actual-code security and no-wrap gates remain separate. |
| SIGMA | Bounded native arithmetic/activation/normalization components; no trained method executor. | The [LayerNorm → matrix plan](../docs/plans/sigma-layernorm-matrix-handoff.md) remains a held historical conditional design, not implementation-approved. An authentic share-to-common-mask primitive and transitive dealer/evaluator separation are required before issuance. Joint security and complete original-ledger layout, work, and cleanup funding remain OPEN. Receiver custody acceptance does not confer joint publication authority; that requires separately approved authority or an explicitly weakened contract. Existing components do not constitute trained execution. |
| FuseFSS | `examples/papers/fusefss.py:experiment` and checked smoke factories; complete generated dealer/two-holder SDK path. Three selections already have generic decoder support (limit four); shared prepared-prompt source integration is landed. | Qualify the current corrected cohort and ordinary oversize refusal with a coherent matching wheel under unchanged caps. Historically cached source-template `hello` had 30 tokens: default `fss_decoder` sequence ≤16 and `fss_source._contract` rows+outputs−1 ≤16 reject that cohort before tape pricing. Historical legacy `user: hi` had three tokens; current corrected `hi` is unknown. The old one-selection pressure stop never accepted and supplies no corrected-cohort evidence or trained fit. |
| BumbleBee | `PrivateEmbeddingLookup(repacking="interleave")` is a bounded component; no complete method SDK factory. | Supply full encrypted OLT, distributed OT and nonlinear execution; B-N1 source/numerical mapping and backend/security selection remain held. Lookup controls do not complete the transformer. |
| PUMA | `examples/papers/puma.py:experiment`; complete compact three-worker generated SDK/gateway path, not trained-qualified pinned full-prefix execution. | Execute an admitted actual trained prefix through accepted private feedback/output. Expanded private-fixture second-RMS refusal is valid for its propagated interval, not a proved propagation bug; compact gateway success does not remove trained-source/range gates. |
| NEXUS | Bounded `PackedEncryptedSoftmax(method="repeated_squaring")` and clear Algorithm 5/shared-owner controls; no trained method SDK factory. | Build the confidential-server-weight dual-key whole executor with its numeric and selection profile. Clear Algorithm 5 is not encrypted trained execution; profile, key/security and lifecycle gates remain held. |
| THOR | Bounded `PackedEncryptedSoftmax(method="square_normalize")` and FFN custody work; no complete encoder SDK factory. | Implement source-bound full BERT encoder/classification with numerical contracts and CKKS backend. FFN custody migration is not the whole method. Use a separate compatible BERT workload, not forced Qwen2 autoregressive generation. |
| CacheMir | Source/calibration descriptors and bounded state/numeric studies; no encrypted-KV method SDK factory. | Supply encrypted KV executor/backend with GQA mapping and numeric certificates. Source/calibration authority, encrypted kernels and complete feedback/selection remain independent held gates. |
| ROSETTA | Source/placement/shared-owner references and clear algebra only; conversion specifications are not implemented encrypted conversion. No full encrypted method SDK factory. | Implement CKKS/LWE conversion and HomComp inside the complete encrypted executor. Conversion key/error graph, numeric/backend and author-parameter gates remain unresolved. |

D51's shared prepared-prompt integration **landed** in `bcde781d` (ancestor of
current HEAD). Current `DelegatedClient._encode` consumes shared prepared prompts;
FSS/PUMA inherit this integration, not the legacy rendering path. Shared GKM/FSS
source-descriptor policies are also landed; zero BOS/EOS false fallback was fixed
in `23ff55f1`, with isolated regression source in `067994a3` (both ancestors).
These source findings alone are not executed qualification. That pre-candidate GKM execution
qualification is the bounded matching-wheel 576-check CPU cohort above, not a
qualification of FSS/PUMA cohorts or other unexecuted custody tests. The
present-empty-template correction remains separate; no result for that correction
is inferred from the GKM cohort.
D51's earlier eight-file candidate passed 115 pure checks and 5/6 matching SDK
checks, including both compact cases: **historical candidate evidence only**, not
qualification of the landed revision or current dirty source. That
576-check qualification is separate from that historical candidate. Expanded private-fixture
second-RMS refusal is sound for its declared interval; trained execution remains
unqualified. Historically cached Qwen `hello` had **30 source-template tokens**
versus legacy three; neither count establishes current corrected `hi` or a fit.
D52's readout/summary
metadata now matches the **already-existing LastToken graph**; it changes no
arithmetic or execution optimizer and proves no checkpoint execution/whole fit.
Do not substitute legacy three-token or four-token metadata for actual prepared-token
admission. Prompt changes invalidate old cohort comparisons; source quotations
alone cannot authorize another checkpoint.

ROSETTA's recovered citation is [HE3DB (CCS 2023)](https://github.com/zhouzhangwalker/HE3DB),
commit `1d8d7827baf32b4094b7547aeeaa9faf59253b26`: **source oracle only**, not a
dependency. HE3DB's integer encoding was recovered, but ROSETTA's actual 53-bit
port, scales, noise and key graph remain unknown; the D37 grid is a proposal,
not recovered author parameters.

Reuse existing `DecoderPlan`, coverage/inventory and SSA bookkeeping; the rejected
duplicate SIGMA/BumbleBee obligation inventory has no immediate backend consumer.
Do not add another inventory or planning layer. Native, resource, security and
author-parameter gates remain distinct; no cap increase is authorized. FuseFSS's
64 MiB native ceiling, 32 GiB tape ceiling and default sequence limit 16 are
distinct and unchanged. Execution recipes and scoped evidence:
[paper experiments](../examples/papers/README.md),
[current implementation status](IMPLEMENTATION-STATUS.md),
[execution decisions](../docs/plans/ten-method-execution-decisions.md),
[GKM SDK](../docs/research/gkm-sdk-reference.md),
[FuseFSS SDK](../docs/research/fusefss-sdk-reference.md), and
[PUMA SDK](../docs/research/puma-truncation-reference.md#bounded-sdk-composition).

## Manuscript-ready coverage table

A complete decoder must cover token lookup, the model body, output selection, persistent state, and failure behavior.
A serving rank additionally needs matched complete-request measurements and an accepted security and numerical contract.
The source identifiers below link to the detailed qualifications.

| Selected method | Executable PLLM scope | Available local evidence | Principal missing contract |
| --- | --- | --- | --- |
| [Gupta–Katz–Miers](#gkm) | Shared-linear and boundary primitives exist separately. | Only static comparator qualification exists. | The two-worker lookup/body/head composition, verification, and decoder contracts are missing. |
| [Maverick](#maverick) | A bounded coded matrix–vector operator exists. | Synthetic operators pass. Admission rejects two larger shapes. | Code certification, preprocessing ownership, transport, and decoder integration are missing. |
| [SIGMA](#sigma) | CPU gates occur in a changed PLLM decoder. | Bounded conformance and complete Qwen response pairs exist. | Original protected operations, dealer, numerical behavior, and state need qualification. |
| [FuseFSS](#fusefss) | A fused gate supports generated decoder integration. | Gate costs exist. Completed checkpoint pairs use unfused gates. | General compilation and complete fused decoder measurements are missing. |
| [BumbleBee](#bumblebee) | Interleaving supports bounded encrypted lookup. | Lookup passes. Clear requantization fails exact fidelity. | Distributed setup, nonlinear protocols, and complete decoder integration are missing. |
| [PUMA](#puma) | Decoder and state interfaces remain pending. | No local method measurements exist. | Three-party arithmetic, lookup, nonlinear operations, and state are missing. |
| [NEXUS](#nexus) | A bounded CKKS softmax operator exists. | Synthetic outputs pass. Checkpoint scores exceed the local range. | Complete attention, refresh, output handling, and state are missing. |
| [THOR](#thor) | A different bounded CKKS softmax operator exists. | Synthetic outputs pass. Checkpoint scores exceed the local range. | Source kernels, approximation schedules, refresh, and decoder integration are missing. |
| [CacheMir](#cachemir) | Bounded CKKS interleaved append and attention read. | Local two-head, five-token experiment crosses both cache boundaries. | Trained state, refresh, and token feedback remain pending. |
| [ROSETTA](#rosetta) | Bounded BFV segmented affine lookup preserves the encrypted accumulator. | Local 48-case fixed-point reciprocal experiment. | CKKS/TFHE conversions, scheme selection, and complete decoding remain pending. |

**Table conclusion:** zero of ten methods qualifies for the requested complete-system ranking.
Component results remain useful within their own contracts.
The table makes no claim that any original system cannot satisfy a memory budget.

## Evidence and identity rules

The [primary review](PRIOR-ART-REVIEW.md) and [source manifest](prior-art-sources.json) supply the dated selection evidence.
The [implementation audit](IMPLEMENTATION-EVIDENCE.md) separates complete PLLM adaptations from source-system reproductions.
The [implementation inventory](../docs/data/research/implementations.json) supplies historical component evidence.
The [research method roadmap data](../docs/data/research/planned_methods.json) supplies implementation scope and pending mappings.

Pending mappings are docs-only. The [SDK guard](../python/pllm/components/_planned.py)
rejects reserved `pllm/planned/` component IDs.
The inspected registry's Gupta–Katz–Miers abstract-only description was stale.
The later [source qualification](COMPETITOR-QUALIFICATION.md) supplies the reviewed full paper and selected author code.
The current bounded SDK component supersedes its pending declaration; the
historical table above retains the original audit scope.

The source hashes below identify exact PDF bytes.
An unversioned URL does not identify a particular revision without those bytes.
The audit recomputed all ten cached source hashes and the separately cached BumbleBee final-paper hash.
All eleven matched the existing manifest.
The BumbleBee final snapshot remains in the manifest's temporary cache, which is not a durable publication archive.

The inspected checkout was `06b5d6fc0b768be8460e056e2c3c775825e90738`.
Static comparisons covered ten selected files in the clean-local-v5 installation and the corresponding checkout files.
They included protocol, nonlinear, state, pass, registry, admission, and relevant runtime declarations.
All ten file pairs matched byte-for-byte.
The installed native binary also matched the accepted conformance identity.

| Accepted execution identity | SHA-256 |
| --- | --- |
| Clean-local-v5 wheel | `1811d2d9d5c6cf1360091122a62fd9678031159acab1ab2a278b13b7872d2e8c` |
| Installed native binary | `826c2f41612912c38a2cd902a1988b50a069b4e278f1f05ffdb6980744e42c64` |
| Runtime `BuildRef` | `8a8803783aa2b61f84ac461c209925f911acbc447dc86bdc3120ee384d4c83d9` |

The [historical results](artifacts/conformance/README.md) retain ordinary reports
for the bounded FSS, lookup and softmax adaptations. Build receipts and archive
manifests have been retired; use standard uv/Maturin builds and normal tests.
The historical 46 passing tests do not represent 46 methods or a performance campaign.
Historical cost records retain their original builds, workloads, ownership scopes, and failures.
This audit neither repeats those executions nor transfers their measurements to clean-local-v5.

Author-reported evaluations describe each source paper's own workload and hardware.
They do not fill the missing PLLM comparison cells.

For the qualifications below, W8A8 means eight-bit weights and activations.
Ring32 and ring64 mean arithmetic modulo `2^32` and `2^64`.
Q24 and Q12 indicate 24 and 12 fractional bits.
Function secret sharing (FSS) gives parties shares of a function for protected evaluation.
Homomorphic encryption (HE) permits calculations on encrypted data.
CKKS supports approximate arithmetic, BFV supports integer arithmetic, and TFHE supports Boolean operations and encrypted lookup.

The KV cache stores attention keys and values from earlier tokens.
Resident set size (RSS) measures resident process memory in the stated observation window.

## Detailed qualifications

<a id="gkm"></a>
### 1. Gupta–Katz–Miers

**Primary source.** Gupta, Katz, and Miers, *Private and Verifiable Outsourcing of Open-Weight LLM Inference*, [ePrint 2026/1849](https://eprint.iacr.org/2026/1849).
The reviewed text is [the cached PDF](../papers/r19-open-weight-verifiable.pdf).
Its SHA-256 is `e1863980621e0bbd2d446b43f2d9415318ebeec400b0e6c818685752f6448e1d`.
The fresh PDF request failed with HTTP 403, so current-PDF byte identity remains unknown.

Locators are §4.1/Fig.1, PDF pp.6–7, §4.3/Figs.3–4, pp.9–10, §4.4/Fig.5, pp.10–11, and §5, pp.12–14.
The [author-code review](COMPETITOR-QUALIFICATION.md) pins `kanav99/dvllm` commit `271637be7196d26a5433ca1e62b1a5357e769a5b`.
It establishes source availability, not identity with the authors' evaluated build.

**Executable scope and differences.** [`OpenWeightVerifiableOutsourcing`](../python/pllm/protocols/__init__.py#L216-L218) remains a pending interface.
The source uses dense XOR private lookup and shared linear computation at the same two public-weight servers.
The client owns nonlinear computation, complete vocabulary logits, and full KV state.

Its paper specifies scale 2048, int16 weights, ring64 vectors, and nearest-integer encoding.
Inspected author code uses truncating casts, which leaves a source-to-paper numerical discrepancy.
PLLM's W8A8/ring32 primitives and packed lookup therefore require an explicit adaptation.

The [compiler](../crates/pllm-compiler/src/decoder_boundary.rs#L160-L195) currently admits the coupled boundary only with prepared-body roles.
That four-role candidate is not the missing two-server comparator.

Privacy assumes an honest model owner and non-colluding servers.
The verified construction also uses published commitments and online or batched client checks, with rejection before accepted output.
Its integrity claim permits malicious, colluding servers under the paper's assumptions.
A semi-honest restriction must explicitly omit that integrity guarantee.
The source qualification records unresolved inspected-path randomness and abort behavior without an artifact-wide security verdict.

**Measurements and missing contracts.** The paper supplies author-reported evaluation in its own contract.
Its 179 MB storage and 4 GB client VM figures are not whole-client peak RSS.
PLLM has no complete matched comparator measurement.

The next gates are the admitted two-worker topology, source-specific lookup and verification, numerical bounds, fresh randomness, and complete state and sampler conformance.
Whole-client memory, simultaneous provider memory, complete traffic, and phase times remain missing.
**Complete decoder: absent as a qualified PLLM comparator. Serving rank: unresolved.**

<a id="maverick"></a>
### 2. Maverick

**Primary source.** *Maverick: Private and Verifiable LLM Inference Made Practical via Matrix–Vector Multiplication Delegation*, [arXiv:2609.10264v1](https://arxiv.org/abs/2609.10264v1), 9 September 2026.
The reviewed [PDF](../papers/r24-maverick.pdf) has SHA-256 `c9570fdeb51a26f9d707bcc7bf485f2001e7d3e15ebdf34815123935a1e8e2a0`.
The relevant locators are §§5.2, 6, and 7.1, Protocol 3, Equation (1), and Appendices A/B.
The original delegates public-weight linear computation to one server with privacy and verification under its coding and dual-LPN assumptions.

**Executable scope and differences.** [`MaverickDelegatedLinear`](../python/pllm/protocols/__init__.py#L178-L208) exposes a bounded matrix–vector operator.
[`coded_delegation_reference.rs`](../crates/pllm-core/src/coded_delegation_reference.rs) owns its preprocessing, fresh sparse masks, and conditional checks.
The operator uses signed-i8 inputs and the BabyBear field, `q = 2,013,265,921`.
It supplies exact centered integer products without decoder scales, biases, logits, or KV state.

Public seeds generate its repeat-accumulate-accumulate codes.
Two weight-41 verification challenges replace the paper evaluation's weight-31 choice.
The cited Appendix B distance bound assumes `q > 2^31`, which does not cover BabyBear directly.
The actual code distance, seeded ensemble, and dual-LPN privacy parameters remain uncertified.
There is no authenticated provider transport or decoder admission.

**Measurements and missing contracts.** The [installed operator cohort](../docs/evidence/research-coded-delegation-cost.json) checks 50,688 synthetic outputs across nine fresh processes.
The [research card](../docs/research/maverick-reference.md) records 51.72/66.45 MB persistent client payload for the admitted full-width shapes.
Both larger MLP shapes reject before allocation.
The [22.90 GB preprocessing lower bound](../docs/evidence/maverick-coded-storage-lower-bound-2026-09-27.json) applies to the specified whole-body layout, not measured RSS.
These are real bounded admission results, not measured failure of the original system.

Certification, an admitted storage design, distributed lifecycle, and complete numerical and request measurements remain missing.
**Complete decoder: absent. Serving rank: unresolved.**

<a id="sigma"></a>
### 3. SIGMA

**Primary source.** *Sigma: Secure GPT Inference with Function Secret Sharing*, [PoPETs 2024(4):61–79](https://petsymposium.org/popets/2024/popets-2024-0107.php).
The final [PDF](../papers/r13-sigma.pdf) has SHA-256 `f911b715b0e0523fa4d77f21c28c6a0440c5be781e67b5b30419f20e505a6ebf`.
Locators are §2.2, PDF p.3, §§2.5–2.6 and 4–5, and §§6–7, pp.10–13.

The source protects model and input in two-party computation with a trusted preprocessing dealer.
Its security model permits static semi-honest corruption of one online party.

**Executable scope and differences.** [`MaskedWireGatedMultiplyQ12`](../python/pllm/nonlinear/__init__.py#L137-L196) supplies a bounded residual-SiLU product.
[`masked_wire_reference.rs`](../crates/pllm-garble/src/masked_wire_reference.rs) and [`masked_wire.py`](../python/pllm/runtime/masked_wire.py) also support compiled CPU regions.
PLLM uses trusted-client float-to-Q24 conversion, floor shifts, Q12 output, and local issuance.
Its CPU distributed point function uses 128-bit seeds rather than SIGMA's packed 127-bit seed and flag representation.

The whole-decoder adaptation keeps attention and other operations client-local under its separate public-weight contract.
It does not reproduce the original protected model, GPU implementation, or full dealer and nonlinear schedules.
[`SigmaFssDecoder`](../python/pllm/protocols/__init__.py#L357-L359) remains pending.

**Measurements and missing contracts.** Bounded execution passes in the accepted family manifest.
Separate [complete-response evidence](../docs/research/nonlinear-decoders.md) exists for a pinned Qwen2.5 adaptation with 30 input and two output tokens.
The [dispatch pair](../docs/evidence/research-nonlinear-dispatch-qwen25.json) records 2,705.809/1,634.109 seconds and 5,716.561 MB of all-link TCP-stream traffic.
A later [material-encoding pair](../docs/evidence/research-nonlinear-material-qwen25.json) is a separate build and cohort.
Neither pair is a SIGMA system measurement.

The [clear numerical diagnostic](../docs/evidence/research-nonlinear-decoder-quality-qwen25.json) has zero exact logit/KV positions out of 48 against unchanged W8A8.
That diagnostic is not protected model execution or representative task quality.
Original role and numerical mapping, protected decoder coverage, quality acceptance, and matched lifecycle measurements remain missing.
**Complete PLLM adaptation: present in a changed scope. Complete SIGMA reproduction and serving rank: unresolved.**

<a id="fusefss"></a>
### 4. FuseFSS

**Primary source.** *FuseFSS: Efficient Secure LLM Inference with Function Secret Sharing*, [arXiv:2606.09551v1](https://arxiv.org/abs/2606.09551v1), 8 June 2026.
The reviewed [PDF](../papers/r14-fusefss.pdf) has SHA-256 `6109399761ab0cc1ca6eb617fec1a811cbe59d474455ce3549467e5a5b77cbf0`.
Locators are §3.1, p.3, §§4–5, Theorems 4.6–4.7, §6, and Appendix B.5, p.15.

The source assumes two online parties, preprocessing, and semi-honest corruption of at most one party.
Model parameters and architecture are public unless otherwise stated.
Its gate-level security statement explicitly permits public shape leakage.

**Executable scope and differences.** `MaskedWireGatedMultiplyQ12(layout="fused")` supplies one CPU multi-view layout under the SIGMA card's changed numerical contract.
The fused and unfused layouts have the same integer function.
Client conversion, local issuance, and relay ownership differ from the source system.
[`FuseFssPredicateFusion`](../python/pllm/passes/__init__.py#L150-L152) remains pending.
The eight-phase gate does not constitute the general compiler or its complete security argument.

**Measurements and missing contracts.** The [operator cohort](../docs/evidence/research-masked-wire-fusion-sdk.json) checks 5,778 outputs across eighteen fresh processes.
At 64 lanes, fusion changes eleven phases to eight and peer frames from 6,020 to 5,552 bytes.
Both-party keys grow from 82,592 to 145,984 bytes in that cohort.

Generated decoder checks and bounded worker transport exist.
The completed real-checkpoint response pairs use the unfused layout, so they cannot establish a fused system cost.
The [older timeout](../docs/evidence/research-nonlinear-decoders-qwen25-timeout.json) lacks the timed-out candidate identity and cannot establish a FuseFSS-specific failure.

General compilation, full operator coverage, distributed security mapping, and complete matched fused/unfused measurements remain missing.
The source's Appendix B.5 also labels its cross-system baseline attempts non-comparable.
**Complete FuseFSS reproduction: absent. Serving rank: unresolved.**

<a id="bumblebee"></a>
### 5. BumbleBee

**Primary source.** *BumbleBee: Secure Two-party Inference Framework for Large Transformers*, [NDSS 2025 final PDF](https://www.ndss-symposium.org/wp-content/uploads/2025-57-paper.pdf).
The final-paper SHA-256 is `184bbe5104f183d4df66db2413f89c96c6c814e0b0ec6297f19745a1fa6e203b`.
Relevant locators are §II.D, p.4, §III/Fig.6, pp.5–7, §V, and §VII.

The local component instead binds the [cached ePrint 2023/1678 PDF](../papers/r22-bumblebee.pdf), §IV/Fig.6.
That PDF has SHA-256 `15583a86593998079d42b8b134dc4f4f5be9ca72a7ced8f31bba05f68893516a`.
These source versions and section numbers remain distinct.

**Executable scope and differences.** [`PrivateEmbeddingLookup`](../python/pllm/protocols/__init__.py#L271-L314) uses `repacking="interleave"` inside a FastQuery-derived lookup.
[`coefficient_repacking.rs`](../crates/pllm-core/src/coefficient_repacking.rs) supplies the ciphertext interleaving mechanism.
The bounded BFV profile uses degree 4,096, plaintext modulus 8,192, and signed packed fields.
Local random-OT issuance and half-gates conversion replace distributed setup and SiRNN.

The original protects model and input against static semi-honest corruption of one party.
Honest one-hot queries and the local dealer remain explicit assumptions.
The reference does not establish the original two-party, private-model transformer security boundary.
The source's HE-to-share boundary includes circuit privacy, which the local adaptation does not establish.
[`BumblebeeTwoPartyTransformer`](../python/pllm/protocols/__init__.py#L226-L228) remains pending.

**Measurements and missing contracts.** The [lookup cohort](../docs/evidence/research-repacked-embedding-cost.json) checks 3,456 integer outputs across eighteen fresh processes.
The accepted family audit separately exercises active interleaving with 43 automorphisms and positive noise budgets.
Neither result supplies full-vocabulary execution or complete decoder costs.
The one-block lookup hides the row within its input table. Choosing a single block
of the Qwen vocabulary in plaintext would reveal the token's block to the provider.
The [all-block design](../docs/research/packed-embedding-reference.md#bounded-cost-evidence)
would avoid that disclosure, but remains a cost estimate outside the one-block admission.

The [clear requantization diagnostic](../docs/evidence/research-packed-embedding-quality-qwen25.json) fails exact logits/KV without execution of encrypted inference.
The [ownership analysis](../docs/research/packed-embedding-reference.md) finds zero released tied-weight bytes while the client retains the output head.

The [layer-0 K component](../examples/benchmarks/qwen_bumblebee_trained_key.py) separately
exercises public W8A8 weights, 128 coefficient-packed BFV channels, K bias and
share-local RoPE. The live generated prefill/decode control checks 256 terminal
codes against a scalar oracle and positive BFV noise budgets after 767 packing
automorphisms per row. The checkpoint-backed variant is defined but unqualified.
The checkpoint command uses the ordinary sampled policy from source slicing through
owned provider retirement, terminal opening and report publication: 24 GiB available
at entry and each child launch, 16 GiB ongoing, 8 GiB aggregate sampled RSS, and zero
swap-used or swapout growth. The operator estimates are separate: peak live phases
are 1,122,315,552 bytes for checkpoint slicing, 149,762,048 for key setup,
386,409,984 for the concurrent projection, and 167,772,160 for terminal opening and
publication. Per-process peaks are estimated at 1,171,414,304 bytes for the client
including the full pinned backing file, and 203,093,504 bytes for the provider;
their simultaneous estimate with 25% margin is 1,718,134,760 bytes.

The [centered lift](../crates/pllm-garble/src/shared_centered_lift.rs) takes one
canonical residue per party in an odd plaintext modulus `p`. The circuit adds
with a carry bit, reduces modulo `p`, then maps the result to
`[-floor(p/2), floor(p/2)]`. The centered value never leaves the circuit. It returns
fresh ring64 shares of `round_even(centered × factor / 2^shift)`. The one-use
frames bind the plan, session, operation, lane and conversion parameters. Local
inputs outside `[0,p)` burn that party’s material; the contract assumes an
honest peer and does not prove remote input validity.

The [common-scale bound](../python/pllm/runtime/shared_attention_bounds.py)
chooses `factor = round_even(2^shift × source_unit / common_unit)` per lane.
Each Q or K lane needs a public producer bound `B < p/2` and its own unit.
The aligned lane bound is `round_even(B × factor / 2^shift)`. Sum the products
of paired lane bounds for a QK score; reject if that sum exceeds the signed
accumulator. Multiplying by `common_unit²` gives the bound in real units before
the public `1/sqrt(head_dim)` factor. The bound includes a separate error
certificate for multiplier approximation and rounding. GQA callers must pair
lanes by the existing head mapping and certify each admitted query/key row pair.
Observed activations are insufficient for producer admission.

Generated centered-lift controls use the shared local-dealer random-OT path.
The fresh Rust 1.85.1 centered-lift run passed both tests. The separate live BFV
control used the prebuilt source-tree extension and verified 256 generated
prefill/decode codes and positive reply noise, with evaluator exit zero and
owned retirement before terminal opening. Its headroom and swap telemetry were
mocked; it provides no trained resource result.
The evaluator receives one label per input bit and decodes only its fresh output
share. Independent base-OT evidence would require parties establishing their
own correlations and is not present here. Ferret extension, authenticated OT
transport, BFV circuit privacy, and trained QK execution are separate gates.

Generated sparse source staging (`a6a830df`) matched the existing slice reader
bit-for-bit. One descriptor read 240,384 BF16 tensor bytes, with a largest tensor
read of 28,672 bytes and 480,768 bytes of FP32 arrays including gamma. Header
bytes are tracked separately; kernel cache was not measured. The trained source
path and resource policy are unchanged.

For the 128-channel BFV K projection, each size-two ciphertext body is 128 KiB.
The prior 448-body estimate counts lists alone at the first reduction barrier:
128 products, 128 embedded LWE ciphertexts, 128 traced leaves and 64 results.
Below are current and proposed evaluator owner counts for one row; key bodies,
serialized copies, and allocator pools are separate.

| Phase | Current | Proposed |
| --- | --- | --- |
| Projection | query + 128 products | query + traced prefix + one product |
| Embedding | query + products + up to 128 embedded outputs | query + traced prefix + one product and its embedded output |
| Trace | query + both 128-entry input lists + traced prefix + trace temporaries | query + traced prefix + input, Galois result and sum; at most 131 bodies |
| First reduction level | 449 bodies at the level barrier, including query; 452 transient peak | retire query; reuse one 128-slot frontier; at most 130 bodies including pair temporaries |
| Mask and send | query, products and packed output; prior reply can still be live | one packed output; release it after reply serialization |

The current provider can also retain the previous row's packed reply until the
next projection returns. The proposed schedule fuses each lane's
product → extract/embed → RNS divide → trace, releasing each input at its last
use. Reduce at strides 64, 32, …, 1 using the same `(j, j+h)` operands, shift,
sum, difference and Galois element as the existing tree. Write the result into
slot `j` only after detaching both inputs. Implementation can reuse the existing
extract/embed, trace and pair operations with an owned leaf producer and one
mutable frontier; no alternate tree or ciphertext batch is needed. The symbolic ownership test checks
the exact ordered expression and operation counts against the existing reducer
(767 Galois applications at width 128); logical peak falls from 452 to 131
bodies (56.5 to 16.375 MiB), excluding a prior-row reply. This schedule is a
control, not a change to the BFV path.

Both roles still own 4.50 MiB of raw Galois key bodies during projection. The
client additionally owns secret-key state and the serialized setup frame. The
evaluator's per-lane RNS frame/load, 65,552-byte extracted LWE, serialization
copies, Python objects and SEAL pools are outside the ciphertext body count.
Released objects need not return pages to the OS; the control does not measure
pool high-water marks or RSS. The release schedule leaves setup, one encrypted
query, one masked reply and one terminal share per row unchanged in size and
format. Terminal reconstruction still follows provider exit and owned
retirement; the controller retains 512 bytes per role per row in terminal
shares (5,120 bytes total).

**Generated native differential (`da2fc9f2`).** One local run, serial arms,
one-thread caps, prebuilt source-tree extension, Python 3.13.15 arm64 and
TenSEAL 0.3.17. Each arm passed its independent 640-code oracle; all codes
matched across arms. Both providers exited successfully and retired before
terminal opening or report publication.

| Metric | Baseline | Owned |
| --- | ---: | ---: |
| Sampled peak aggregate RSS (bytes) | 278,429,696 | 242,450,432 |
| Sum of timed rows (s) | 3.818790 | 3.862238 |
| Reply noise (bits, prefill 0–3 then decode 4) | 22, 22, 22, 22, 22 | 21, 22, 21, 21, 21 |
| Symbolic peak ciphertext bodies, excluding prior-row reply | 452 | 130 |

Elapsed wall time was 8.52 s (pytest: 8.32 s). Per-row times in order were
0.7911, 0.7526, 0.7426, 0.7699, 0.7625 s (baseline) and
0.7660, 0.7769, 0.7577, 0.7910, 0.7707 s (owned). Both arms sent
4,821,504 bytes of BFV setup, plus 115,200 bytes of public weights. Each
prefill row had 135,339 query, 135,346 reply and 686 terminal-share frame
bytes; decode had 135,338, 135,345 and 685 bytes, respectively. These are
frame lengths before the outer transport length prefix. Actual host pressure
was normal before and after; available estimate rose from 10,767,876,096 to
12,150,669,312 bytes. Swap used (2,336,030,720 bytes) and swapouts
(92,303,281 pages) were unchanged. Test admission telemetry was mocked; RSS
was sampled across the controller and owned processes, with no per-role
breakdown or SEAL pool high-water measurement.

The one-bit noise difference was observed across separately keyed and
encrypted arms. Each arm creates a fresh secret and Galois keys, encrypts
fresh queries, and samples fresh plaintext masks with `secrets.randbelow`.
Those inputs were not held fixed, so the measured difference cannot be
attributed to retirement order. The symbolic control checks the same
per-output operation tree. A scheduling-only noise comparison would need
the same serialized keys and query plus the same mask in both arms of a
generated control.

**Next supervised trained slice.** Scope is pinned layer-0 full-width K
with four prefill rows and one decode row and the independent 640-code
terminal oracle. The generated arm RSS figures are aggregate role-pair
baselines, not trained estimates by themselves. The bounded reader accounts
for 240,384 BF16 payload bytes, at most 65,544 metadata bytes including the
length prefix under its generated cap, 28,672 bytes per tensor read, and
480,768 bytes of live FP32 arrays (477,184 after normalization and gamma
retirement). The owned evaluator's 130 symbolic bodies are 16.25 MiB;
the generated measured RSS already includes evaluator allocations, so do not
add that body subtotal again. Starting from the owned sample, adding the FP32
arrays, maximum raw metadata and largest payload buffer, then applying 25%
gives a **289.71 MiB planning subtotal**. This omits unmeasured source cache,
parsed metadata and normalization scratch, pool high-water and inter-sample
peaks. Keep the existing conservative trained quote: 988,097,824 bytes of
checkpoint backing plus 386,409,984 bytes of estimated projection phase
(149,762,048 client setup, 203,093,504 provider peak, 33,554,432
allowance), or **1,638.54 MiB with 25% margin**. These per-role figures
are source estimates. Neither quote changes admission.

**Generated bounded entrypoint (live, local).** `b7ad6645` added `--bounded`
with a 290-entry pinned BF16 schema, complete range validation and four
selected tensor reads. The original slice reader and packer remain the
default. `e5196926` adds the isolated live test with a full-size sparse
safetensors fixture and local snapshot symlink. From the repository root:

```sh
env PLLM_TEST_BUMBLEBEE_BOUNDED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=python \
  .venv/bin/python -m pytest -q \
  tests/test_qwen_bumblebee_trained_key.py::test_live_sparse_bounded_cli_to_owned_provider
```

One pass in 4.22 s pytest / 4.43 s wall (3.797 s summed operator rows), on
Python 3.13.15 arm64 and TenSEAL 0.3.17. Effective benchmark, test and Python
runtime inputs matched `e5196926`. The actual SEAL `Ciphertext` class came
from `_sealapi_cpp.cpython-313-darwin.so` (SHA-256
`218c23e6ce1291f5ef91f5db35be19fe6dbe901132366732acdb8895bde51b14`);
source-tree `python/pllm/_native.abi3.so` SHA-256 was
`f9de6f7347b4f6be0f01e9f244a7a4a732f985f78aba456eb9778a9fbde0da6f`.
Both binaries were unchanged after the run.

The `--bounded` CLI entrypoint launched one real `--owned-provider` child.
It matched all **640 exact integer oracle codes** and retained **21 bits
of reply noise** on each of five rows. Setup was 4,821,504 B; query/reply/
terminal-only frames were 135,339/135,346/686 B per prefill row and
135,338/135,345/685 B for decode, before outer length prefixes. Staging
read 240,384 B of tensor payload and 32,288 B of shard metadata; file cache
and SEAL pool high-water were unmeasured. Aggregate controller/owned-process
RSS was sampled at **240,156,672 B (229.03 MiB)**. Admission telemetry was
mocked for this generated test only; separately observed host pressure was
normal before/after, headroom was 11,134,402,560 → 11,608,686,592 B, and swap
usage and swapouts were unchanged. Each terminal opening asserted child exit
0, retirement acknowledgement and absence of the report; the completed
report followed with no resource cleanup errors or residual provider.

That historical run used the stock 24/16 GiB thresholds. See the
live-telemetry bounded control below for the current priced policy.

**Generated native centered lift → retained KV → raw grouped QK (live,
local).** `7880d56164afc9077d7dff4f6796fc51ef47c4c0` replaces the
`64da2d05` transport callback with one `CenteredLiftParty` endpoint per
role and lane. The test-only dealer never receives live residues. Opaque
frames bind the plan, session, request, position, exact scale, head geometry
and lane. Each role stages its completed K row with a generated V share and
commits to its local `SharedKVCache` after peer readiness. Shared multiply
and sum compute raw QK with 14 query heads and two KV heads, seven query
heads per KV head. The roles ran in one pytest process with an in-memory
peer transport; there were no provider subprocesses.

The clean pinned checkout was unchanged before and after. The wheel was
built from it with offline, locked Rust 1.85.1, Maturin release `-j 1`,
and a disposable Cargo target. The validation reused that wheel:
`pllm_run-0.1.0a2-cp311-abi3-macosx_11_0_arm64.whl`, SHA-256
`215154c77a1f45b9b060aa0227ac7a0ec3e0e885eb04f92832919cf3241b0d42`.
Installed `pllm/_native.abi3.so` SHA-256 was
`df5dd7bd8d4f66840037913879ebdfa78c78bcab2cb0b053dfee9f929480f526`.
Both `pllm` and `pllm._native` resolved in the isolated wheel installation;
the benchmark and tests resolved in the pinned checkout. The first
offline dependency resolution stopped on a missing compatible
`cryptography` wheel. The passing invocation used an offline no-dependency
install and appended the workspace virtualenv's site-packages via a plain
path in the isolated virtualenv only. Verified fallback versions:
cryptography 46.0.7, pytest 9.1.1, NumPy 2.5.3, and TenSEAL 0.3.17.

From the pinned checkout, with `WHEEL` pointing to the verified wheel,
`DEPS` to the absolute workspace site-packages path, and `../venv` a fresh
sibling Python 3.13.15 arm64 virtualenv:

```sh
uv pip install --offline --no-deps --python ../venv/bin/python "$WHEEL"
printf '%s\n' "$DEPS" > ../venv/lib/python3.13/site-packages/zz_workspace_dependencies.pth
/usr/bin/time -l env PLLM_TEST_BUMBLEBEE_NATIVE_LIFT=1 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 \
  NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  ../venv/bin/python -E -s -m pytest -q -x -o pythonpath= --basetemp ../pytest \
  tests/test_qwen_bumblebee_share_handoff.py
```

**18 passed** in 1.56 s pytest / 1.67 s wall. Independent ties-to-even and
integer dot-product oracles matched **640/640 K codes** and **70/70 raw
QK scores**. The test checked per-role retained-prefix order and V shares,
rollback and retirement after a mid-row crossed-lane fault, crossed-role
retirement, and opaque-frame and append replays. Both roles and their
loopback sockets retired before terminal comparisons; pending endpoints
were cancelled. Peak process RSS from `time -l` was **69,074,944 B
(65.88 MiB)**. Actual host pressure was normal before and after; available
headroom was 11,381,784,576 → 11,363,745,792 B. Swap used (2,336,030,720 B)
and swapouts (92,303,281 pages) were unchanged. Disabling plugin autoload
produced one warning for an unused pytest-asyncio config option.

**Generated bounded BFV → centered lift → retained KV → raw grouped QK
(live, local).** `3e93bb3186db0ee97907dae487fe1dfb2de37793` uses the
bounded sparse fixture and owned coefficient packer. The evaluator thread
consumes its rotated mask locally; only the client role owns the BFV secret
key and consumes the rotated masked-decryption share with bias. No raw
residue pair or BFV terminal frame is emitted. The lift and QK use local
dealer material, and Q/V shares are generated.

Run from a clean detached checkout at that commit with the isolated
`7880d561` wheel, native hash, Python version and dependency fallback
described above. `pllm` and `pllm._native` resolved from the isolated
installation; benchmark modules resolved from the pinned checkout.
Production wheel inputs were unchanged between the pins; the only changed
Rust file under `crates/` is a `#[cfg(test)]` compiler fixture. TenSEAL's
`_sealapi_cpp.cpython-313-darwin.so` SHA-256 was
`218c23e6ce1291f5ef91f5db35be19fe6dbe901132366732acdb8895bde51b14`.
Use a fresh sibling pytest scratch path:

```sh
/usr/bin/time -l env PLLM_TEST_BUMBLEBEE_BFV_LIFT=1 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 \
  NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  ../venv/bin/python -E -s -m pytest -v -x -o pythonpath= --durations=2 \
  --basetemp ../pytest-bfv-lift \
  tests/test_qwen_bumblebee_trained_key.py::test_live_bounded_bfv_consumes_local_residues
```

**Both arms passed** (6.15 s success, 6.01 s refusal; 12.27 s pytest /
12.39 s wall). Peak pytest process RSS across both arms was **142,245,888 B
(135.66 MiB)**, measured by `time -l`. Success matched **640/640 K codes**
and **70/70 raw QK scores** against independent integer oracles after both
roles retired; KV ordering and V retention passed. BFV setup was
4,821,504 B; query/reply assertions were 135,339/135,346 B per prefill
row and 135,338/135,345 B for decode, excluding outer length prefixes.
Terminal BFV traffic was zero. All five reply noise budgets were positive;
exact bit counts and composed peer-wire totals were not recorded.
Final-lane malformed labels were refused before the faulting role sent
readiness. Both original four-row KV objects remained intact, endpoints
and unused preprocessing retired, and nothing was opened or published.

Source and native binary identities were stable. Actual pressure was normal
before and after; available headroom was 11,687,051,264 → 11,662,639,104 B.
Swap used and swapouts stayed at 2,336,030,720 B and 92,303,281 pages.
This ordinary generated test used no checkpoint or trained admission.
Same-process role ownership does not qualify separate-process custody;
bilateral readiness does not establish distributed atomic commit.

**Generated full-width BFV Q/RoPE (live, local processes).**
`157c827cd862fe3e690883ec9e4e73876bbd3c0f` uses one encrypted decode
query at position 4 and four owned packing blocks of 256, 256, 256 and
128 contiguous lanes (14 heads × 64). The provider keeps independent
full-coefficient masks; the client decrypts masked replies and adds local
bias. Both apply fixed-point RoPE locally. This control opens rotated
residues only at the terminal scalar oracle, after both roles exit.

Reproduce from that clean detached checkout. Set `PYTHON` to the absolute
path of the isolated Python 3.13.15 environment with the `7880d561` wheel
and dependency fallback above. Wheel SHA-256:
`215154c77a1f45b9b060aa0227ac7a0ec3e0e885eb04f92832919cf3241b0d42`;
installed native SHA-256:
`df5dd7bd8d4f66840037913879ebdfa78c78bcab2cb0b053dfee9f929480f526`;
TenSEAL 0.3.17 `_sealapi_cpp.cpython-313-darwin.so` SHA-256:
`218c23e6ce1291f5ef91f5db35be19fe6dbe901132366732acdb8895bde51b14`.
Benchmarks resolved from the detached checkout; the owned packer and native
extract/embed/divide resolved from the wheel. Their sources were unchanged
between the pins. Run with normal host pressure and available headroom:

```sh
/usr/bin/time -l env PLLM_TEST_BUMBLEBEE_NATIVE_Q=1 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 \
  NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  "$PYTHON" -E -s -m pytest -v -x -o pythonpath= -o junit_family=xunit1 \
  --durations=3 --junitxml=../q-native.xml \
  tests/test_qwen_bumblebee_query_rope.py::test_live_generated_q_decode_owned_blocks
```

**All three arms passed** (16.08 s pytest, 16.19 s wall). Success matched
**896/896 Q codes**; reply noise budgets were **22, 22, 22, 22 bits**.
Application frames were 135,265 B for the query and 135,265 / 135,267 /
135,267 / 135,266 B for the replies (676,330 B total), plus 4,821,504 B
of padded setup and a 1 B readiness acknowledgement, excluding pipe
prefixes and terminal oracle traffic. Missing the final block or swapping
the last two retired both roles with clean exits and EOF on both terminal
channels; neither arm opened or published output. Role windows were
5.250 / 5.294 / 5.387 s for success / missing / swapped. `time -l`
reported **116,457,472 B (111.06 MiB) maximum process RSS**; simultaneous
aggregate RSS, per-role peaks and SEAL pools were not measured. Pressure
was normal; available headroom was 11,382,587,392 → 11,846,582,272 B;
swap used and swapouts stayed at 2,336,030,720 B and 92,303,281 pages.
This generated control did not access a checkpoint or qualify trained Q,
centered-lift process custody, or security.

**Generated BFV Q → centered lift → resident K → raw grouped QK
(live, in-process).** `07ab13dda97e6e7fc5ea93cbe14b2df31be0d791`
consumes each role's own Q residues after admission of the four ordered
blocks and scores against that role's retained K. The commitment binds the
full K schedule, Q geometry, exact lane scales and bounds, decode position
and cache generation. Centered lift aligns Q directly to the admitted K
unit; raw grouped QK consumes certified per-head bounds. Neither rotated Q
nor K is opened. The extra 896 lane pairs require
1,792 endpoints, 1,792 bilateral lift exchanges and 1,640,576 B of native
lift frames (source-derived, excluding outer transport and provisioning).
The five-key raw QK still uses 4,480 scalar products for 70 scores.

Run from the clean detached source above using the same verified isolated
`7880d561` wheel, native binary and TenSEAL 0.3.17 hashes as the Q/RoPE
control. Python 3.13.15 arm64 loaded the runtime and native modules from
the isolated wheel, benchmarks from the pinned checkout, and TenSEAL
from the lower-priority dependency path. With `PYTHON` and host preflight
as above, use fresh sibling output paths:

```sh
/usr/bin/time -l env PLLM_TEST_BUMBLEBEE_BFV_QK=1 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 \
  NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  /usr/bin/perl -e 'alarm 120; exec @ARGV or die "exec: $!"' \
  "$PYTHON" -E -s -m pytest -v -x -o pythonpath= --durations=2 \
  --basetemp ../pytest-qk --junitxml=../qk-native.xml \
  tests/test_qwen_bumblebee_trained_key.py::test_live_bfv_query_joins_resident_keys
```

**Both arms passed.** The success arm matched **70/70 raw QK scores**
against an independent integer oracle after both roles retired. The final
Q lane refusal spent all 1,536 issued Q+K lane pairs, cleared both local
inventories and closed both role peers. The original five-row K/V objects
were retained by identity but became inaccessible; no scores were
emitted. Success/refusal took 13.15/12.95 s; total was 26.23 s pytest /
**26.35 s wall**. `time -l` measured **191,381,504 B (182.52 MiB)** maximum
RSS for the single pytest process containing both role threads. Per-role
RSS and SEAL pools were not measured.

Both arms asserted positive noise on all five K replies, 4,821,504 B of
K setup, 135,339/135,346 B K query/reply per prefill row and
135,338/135,345 B for decode, with zero K terminal bytes. Exact Q noise,
Q traffic and total composed peer traffic were unmeasured. Host pressure
was normal; available headroom was 11,837,997,056 → 11,800,903,680 B.
Swap use and swapouts stayed at 2,336,030,720 B and 92,303,281 pages.
This generated-only run used no checkpoint or trained admission and
does not qualify separate-process custody.

**Bounded trained K source pin.** Supply `--expected-source-sha256 HEX`
alongside `--bounded` to verify the config and every byte used by the
layer-0 K/RoPE diagnostic before projection starts. Obtain `HEX` from an
independently authenticated checkpoint artifact; a digest calculated from
the same unverified local cache does not establish provenance. The
transcript does not cover unused tensor payloads or qualify the full shard.
Its versioned format is:

1. UTF-8 `pllm.bumblebee.layer0-k.source.v1`, model ID, and revision,
   each followed by one NUL byte.
2. Shard file size and raw config length as two little-endian `u64`
   values, followed by the raw config bytes.
3. For each bounded read, little-endian `u64` offset and length followed by
   the raw bytes. Read order is the 8-byte Safetensors header length and
   full raw header, embedding rows for token IDs `9707,11,1495,0,198`,
   the layer-0 input RMSNorm vector, K weights in eight consecutive
   16-row chunks, and the K bias vector. Physical offsets come from the
   full validated header.

Hash those records with SHA-256. The verifier uses only existing staged
reads, keeps the descriptor and inventory checks, and refuses mismatches
before normalization, BFV setup, or publication. The separately admitted
trained diagnostic remains a terminal K/RoPE oracle.

**Digest-bound synthetic sparse source, real telemetry (live, local).**
Clean `637890439e826a2ab91ac393ae11ebb923bb8c6c` used the isolated
`7880d561` wheel above (native SHA-256
`df5dd7bd8d4f66840037913879ebdfa78c78bcab2cb0b053dfee9f929480f526`),
Python 3.13.15 arm64, and TenSEAL 0.3.17. With `PYTHON` pointing to that
installation and `../pytest-priced` fresh:

```sh
/usr/bin/time -l env PLLM_TEST_BUMBLEBEE_BOUNDED=1 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 \
  NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  "$PYTHON" -E -s -m pytest -v -x -o pythonpath= --basetemp ../pytest-priced \
  'tests/test_qwen_bumblebee_trained_key.py::test_live_sparse_bounded_to_owned_provider[digest-bound]'
```

**1 passed (4.80 s wall):** 640/640 exact integer oracle codes, 22-bit
noise on all five replies, and 240,384 selected BF16 bytes. Setup was
4,821,504 B; query/reply frames were 135,339/135,346 B per prefill row and
135,338/135,345 B for decode. The provider exited cleanly and retirement
was acknowledged before opening and publication. The report records
`synthetic_sparse_fixture`, **226,607,104 B (216.11 MiB)** sampled aggregate
RSS and zero swap growth. Pressure was normal and host swap counters
were unchanged before/after. No real checkpoint was read.

The bounded trained CLI uses the same live monitor with an allocation
estimate of 2,056,286,440 B including 25% margin and full shard backing,
plus a 2 GiB reserve: 4,203,770,088 B at entry/provider launch and
2,147,483,648 B ongoing. The 8 GiB sampled aggregate RSS cap, normal
pressure and zero swap growth apply through publication. The mapped
comparator keeps 24/16 GiB. Synthetic RSS does not bound trained RSS.

**Independent pin provenance.** The [publisher tree at the exact revision](
https://huggingface.co/api/models/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775)
records LFS SHA-256 `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`
for the 988,097,824 B `model.safetensors`. The publisher's [raw config](
https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/raw/7ae557604adf67be50417f59c2c2f167def9a775/config.json)
is 659 B, Git blob `0dbb161213629a23f0fc00ef286e6b1e366d180f`, SHA-256
`18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45`.
Both match the repository's [recorded file pins](../tests/fixtures/qwen25_checkpoint_files.json)
and [FuseFSS oracle](../examples/papers/fusefss_qwen_oracle.py).
In a separately supervised source-only step, verify exact sizes and
whole-file SHA-256 using bounded streaming on a stable read-only snapshot.
Derive the v1 range digest from those authenticated bytes, retaining file
identity across verification and derivation; emit the pin only after both
whole-file checks pass. From the frozen checkout, set `PYTHON` to the
verified isolated installation and `ATTEST` and `REPORT` to distinct new
files in existing directories. Run the two steps under separate supervision:

```sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1

"$PYTHON" -E -s -m examples.benchmarks.qwen_bumblebee_trained_key \
  --attest-source --output "$ATTEST"

# Only after successful attestation and trained-slot admission:
PIN=$("$PYTHON" -E -s -c 'import json,sys; print(json.load(open(sys.argv[1]))["expected_source_sha256"])' "$ATTEST")
"$PYTHON" -E -s -m examples.benchmarks.qwen_bumblebee_trained_key \
  --bounded --expected-source-sha256 "$PIN" --output "$REPORT"
```

Attestation launch floor is 3,722,064,488 B: 1,259,664,672 B for
the full source backing, staging, process allowance and 1 MiB streaming
scratch; 314,916,168 B margin; and 2 GiB host reserve. It uses the same
ongoing reserve, RSS cap, pressure, swap and publication checks as the
bounded run. The source descriptor closes before publication. Attestation
creates no provider, checkpoint copy, or retained tensor payload.

**Trained no-wrap refusal; generated bias-envelope control.** The first
attested trained attempt at `f32f9dd5` refused before BFV setup:
`trained K with bias exceeds its no-wrap BFV range`. Both roles had
selected precision using only the public dot bound; the client added
encoded bias afterward and found the signed certificate invalid. No
provider, terminal result, or trained accuracy measurement followed.

The generated opt-in planner instead includes a per-lane bias bound
`ceil(abs(bias)/(scale_floor * weight_scale))` before choosing precision.
The provider receives only the fixed-version public bias vector, bound
to the public weights and position schedule by a checksum. Both roles
compute the same precision. The client alone checks its actual scale,
encoded bias, and error allowance before BFV setup. The nominal synthetic
floor is `1/64` and its absolute error budget is `16`; the local estimate
reports activation quantization, weight quantization, bias rounding and
rotation rounding separately. The floor and budget are fixture parameters,
not trained limits. The synthetic 128-lane position-zero witness falls
from 5 bits with an unsafe bound of 558,450,688 to 4 bits with a safe
bound of 279,225,344. The generated plaintext control checks all 640
signed codes for `[1, 2, 5, 64]` against the independent scalar oracle.

The BFV packet is defined but unrun: set `PLLM_TEST_BUMBLEBEE_PUBLIC_ROPE=1`
and run `tests/test_qwen_bumblebee_trained_key.py::test_live_generated_public_bias_rope`
in the isolated environment used above. Both arms require clean
provider retirement before terminal opening; the success arm checks
positive noise on every reply, and the late-oracle fault withholds the
report. A trained profile still needs an independently justified floor
and error tolerance for the declared 896-input/128-output geometry and
five positions, then actual local admission and trained oracle/noise
checks. The generated profile is unavailable from the trained CLI.

**Frozen CPU precision diagnostic (trained BFV remains gated).** The isolated
`pllm.bumblebee.layer0-k.clear.v2` diagnostic stages the same digest-bound
source and compares three clear calculations over the same five positions:

- **Fixed:** smallest public dyadic step `2^e` with `e` in `[-24,16]` that
  covers `sqrt(896) * max(abs(gamma)) * (1 + 2^-16)` in codes `[-127,127]`.
  Select 8–4 RoPE fraction bits per public position.
- **Restricted:** smallest dyadic floor on that same grid allowing 8–5
  fraction bits at every position using only public weights and bias. Use
  adaptive `max(abs(x))/127` locally for nonzero rows; refuse underfloor
  rather than changing precision. Exact zero rows use the public floor.
  Both profiles check the gamma-weighted RMSNorm domain locally, with
  zero gamma requiring zero activation.
- **High-precision Q8:** adaptive Q8 dot product with float64 dequantization,
  original bias and float64 RoPE; a quality comparator without BFV limits.

Both candidate profiles use ties-to-even without clipping and widened
`127 * sum(abs(d*w + c*w_partner))` plus the public encoded-bias envelope.
They compare all 640 signed codes with a scalar integer oracle. Independent
scalar float64 projection and RoPE provide the quality reference. The
slice-only screens are NRMSE ≤ 5%, maximum error / reference RMS ≤ 25%,
and NRMSE ≤ comparator NRMSE + 1 percentage point. A zero reference
requires exact zero for each candidate and makes the NRMSE delta
unavailable. If Q8 disagrees with a zero reference, its result is
`zero_reference_mismatch` with finite maximum absolute error and no
relative metrics; both candidates are still evaluated. Only aggregate
metrics, aggregate error contributions
(activation, weight, bias, rotation), public schedule, or a fixed refusal
category are published. Source, oracle and resource faults withhold the
report. No private scales, activations or codes are published.

The authorized run at `03412a602246eebf18f666e845b6ee0f555b4397`
completed both candidates' integer-oracle checks; both returned the aggregate
`accuracy` refusal. Q8 measured 0.03167% NRMSE and 0.21652% maximum error
relative to reference RMS. These categories do not identify which candidate
screen failed or which error contribution dominated.

To reproduce that diagnostic, use the verified isolated `PYTHON`
above, the clean frozen diagnostic source checkout, and a new `CLEAR_REPORT`
in an existing directory:

```sh
env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 \
  "$PYTHON" -E -s -m examples.benchmarks.qwen_bumblebee_clear_diagnostic \
    --expected-source-sha256 036ad42b96af14e6792fca23eb8aab6eebbb5b1ba976fa423883533050358c92 \
    --output "$CLEAR_REPORT"
```

The diagnostic prices 988,097,824 B of source backing within the
1,258,616,096 B staging phase, plus 16 MiB CPU scratch, 318,848,328 B
margin and a 2 GiB host reserve: 3,741,725,288 B at entry.
The existing 2 GiB ongoing reserve, 8 GiB sampled aggregate RSS cap,
normal pressure and zero swap growth apply through publication.
This command has no provider or BFV stage. It does not activate the
trained BFV CLI or qualify its noise, accuracy, or quantizer parity.

**Generated raw-dot BFV to wide-ring RoPE (live, in process).**
On clean `89daf7a618a591913d1a25708174d2f830ba39f5`, both arms of
`tests/test_qwen_bumblebee_trained_key.py::test_live_generated_raw_dot_wide_rope`
passed using `PLLM_TEST_BUMBLEBEE_WIDE_ROPE=1`, offline one-thread settings,
TenSEAL 0.3.17, and the isolated `7880d561` wheel and native extension pinned
above. An observation-only wrapper ran the exact pytest selector and options
under the ordinary benchmark resource monitor. The measured
[local report](../target/bumblebee-wide-live.CCY71imV/wide-report.json)
is an ignored run artifact.

- **Success:** one 896-input, 128-output decode row at public input step `1/64`.
  The provider retained its BFV mask share; the client consumed only the
  masked decryption. Each role used identity centered lift (`factor=2`,
  `shift=1`). The client alone added bias in ring64, then both roles applied
  public 16-fraction-bit RoPE to their local shares. After both roles retired,
  all **128 signed codes** matched the independent integer oracle and the
  separate FP64 screen passed. No raw dot or intermediate K was opened.
- **Late-lane fault:** both roles retired after spending all **128 lift pairs**
  (256 endpoints). Four prior KV rows stayed unchanged and inaccessible;
  no terminal row was emitted.
- **Per arm:** one reply with **22 bits** of invariant noise budget;
  **5,207,407 B** BFV traffic (weights 115,204 B, parameters 516 B,
  Galois keys 4,820,996 B, query 135,342 B, reply 135,349 B, each including
  its four-byte transport prefix); **234,368 B** across 512 inner lift
  frames. Outer peer envelopes, handshake, readiness and material delivery
  were outside these byte counters.
- **Both arms:** 2.21 s pytest, 2.49 s full wall; 163,414,016 B maximum
  process RSS and 163,151,872 B sampled aggregate peak RSS with both
  roles in one process. Per-role and SEAL-pool RSS were unmeasured. Live
  admission enforced the 4,203,770,088 B launch floor, 2 GiB ongoing
  reserve and 8 GiB sampled aggregate RSS cap through publication.
  Minimum availability was 11,525,554,176 B, with normal pressure, zero
  swap growth and no cleanup errors.

This qualifies only the generated in-process K slice. No checkpoint,
separate-process custody, grouped QK, trained accuracy, or trained BFV
execution was exercised.

**Next K precision gate: public codebook and two-limb raw dots.**
Freeze the following comparison before evaluating any checkpoint slice:

1. Use the existing public RMSNorm domain, ties-to-even with no clipping,
   and the same exponent grid `[-24,16]` for both codebooks. For
   `M=127` (INT8) and `M=32512` (two limbs), independently select the
   smallest dyadic step `s=2^e` with
   `(M*s)^2 >= 896*max(abs(gamma))^2*(1+2^-16)^2`, using exact
   arithmetic on the finite public gamma metadata. An all-zero gamma
   admits only zero input and selects the grid minimum. Locally enforce the
   existing normalized-domain and code-range checks before setup. Publish
   the step and profile, never per-row scales, codes or fallback choices.
   Compare both with the same wide RoPE, weight codes and FP64 screens;
   the old fixed-profile refusal combined activation, weight, bias and
   BFV RoPE error, so it does not decide whether wide-RoPE INT8 suffices.
2. For two limbs use `h=(q+127)//255`, `l=q-255*h`.
   This is bijective over `[-32512,32512]` to `[-127,127]^2`;
   every boundary and sign transition fits. Encrypt distinct low and high
   queries under the same setup with independent randomness and fresh
   provider masks, including when a limb is all zero. Bind limb name/order, the public codebook, weights,
   phase/position, lane and fresh request/session to each cohort. For one
   limb the certificate is `D_j=127*sum_k(abs(w_jk)) <= 14,451,584`,
   below the signed BFV ceiling 536,846,336. Center-lift each limb
   independently; each role computes `l_dot + 255*h_dot` on its own
   ring64 shares. Do not scale or add limbs in BFV: the combined dot bound
   `256*D_j` can reach 3,699,605,504.
3. Encode bias once on the client as `round_even(bias_j/(s*s_wj))`
   in raw dot units. With common public dyadic weight unit `S >= max(s_wj)`,
   retain the existing wide plan: output step `s*S/2^16` and public
   signed coefficients `d_j,c_j` including the corresponding weight-scale
   ratios. Certify
   `abs(d_j)*(256*D_j+abs(b_j)) + abs(c_j)*(256*D_partner+abs(b_partner)) < 2^63`
   in widened integers before setup; replace `256` by `1` for INT8.
   The coarse two-limb dot-only wide bound is 484,914,692,620,288; the
   actual bias-inclusive checks are mandatory. Keep cache staging private
   until both complete limb cohorts validate and pass readiness. A swapped,
   missing or replayed high limb burns outstanding material and leaves the
   prior KV rows untouched and inaccessible. Reconstruct only after both
   owners retire. Grouped QK still needs its own signed accumulation proof.
4. Error is an independent gate: public input error is at most `s/2`
   per scalar and contributes at most `(s/2)*sum(abs(w_dequant_j))`
   per raw projection lane. Two limbs give up to a 256-fold smaller step
   on this grid; weight quantization is unchanged, bias is rounded once,
   and f16 coefficient rounding remains. Apply the same 5% NRMSE,
   25% max/reference-RMS and +1 percentage-point Q8 delta screens
   (exact zero when the reference is zero). Do not select the codebook
   by retuning the public domain or thresholds to these five rows.

**Source quote, not a measurement:** two limb projections per row,
1,534 Galois applications and 256 identity lift pairs per row. With the
current pad sizes and one setup, decode is 5,478,098 B BFV plus
468,736 B inner lift frames. Five rows are 7,643,642 B BFV plus
2,343,680 B inner lift frames. These BFV totals include four-byte prefixes
and assume the existing query/reply frame lengths; add any new limb
headers, peer envelopes, readiness and provisioning separately. Sequential
limbs can reuse evaluator scratch and retain a single extra 1 KiB ring64
row per role; RSS/SEAL-pool peaks and elapsed time need measurement.
Require positive invariant noise on every reply independently.

The generated implementation binds a 32-byte limb operation digest in each
BFV query and reply (+39 B per frame). The decode quote with actual headers
is 5,207,485 B BFV / 234,368 B inner lift for fixed INT8, and
5,478,254 B BFV / 468,736 B inner lift for radix-255. The latter adds one
896-byte client activation digit row and one 1,024-byte retained lifted-dot
row per role. These are explicit array sizes over the one-limb path;
transient NumPy arrays, ciphertext/padded-frame scratch, provisioning, peer
envelopes, handshake/readiness, socket buffers and SEAL pools are outside
the workspace delta. The five-row radix-255 traffic calculation with these
headers is 7,644,422 B BFV / 2,343,680 B inner lift; the generated implementation
admits only the decode row.

Lightweight tests cover endpoint, ties-to-even, domain and frame binding,
128 signed codes and FP64 screens for each profile with stub lift endpoints,
and high-limb faults. Final-high-lane failure spends all 256 pairs; swapped
high binding is refused after spending the 128 low pairs, before taking
any high endpoints. Both keep the four prior KV rows inaccessible and
produce no terminal row. All four native arms passed at clean
`24a25648c97ae691cf602f631352f30fc01edf3b`, using the pinned isolated
`7880d561` wheel/native extension and TenSEAL 0.3.17. An observation-only
wrapper ran this selector under the live resource monitor:

```sh
env PLLM_TEST_BUMBLEBEE_PUBLIC_CODEBOOK=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 \
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$PYTHON" -E -s -m pytest -v -x -o pythonpath= \
  tests/test_qwen_bumblebee_trained_key.py::test_live_generated_public_codebook_rope
```

| Generated decode case | BFV bytes | Inner lift bytes | Reply noise (bits) | Case wall | Cumulative process RSS high-water (B) |
|---|---:|---:|---:|---:|---:|
| Fixed INT8 | 5,207,485 | 234,368 | 22 | 1.040 s | 165,478,400 |
| Radix-255 | 5,478,254 | 468,736 | 22, 22 | 2.021 s | 166,805,504 |
| Final-high-lane fault | 5,478,254 | 468,736 | 22, 22 | 1.951 s | 166,838,272 |
| Swapped-high fault | 5,478,254 | 234,368 | 21, 21 | 1.770 s | 185,466,880 |

Both successes matched 128/128 signed codes and passed the independent FP64
screens, opening only after role retirement. In both faults, roles retired,
inventories cleared, four original KV rows stayed unchanged and inaccessible,
and no terminal row was emitted. Final-high spent 256 pairs; swapped-high
spent 128 low pairs and took no high endpoints. BFV traffic counts setup and
prefixes; lift bodies exclude peer envelopes, handshake, readiness and
provisioning. Both roles ran in one process; no per-role, independent per-case,
or SEAL-pool RSS measurement. Full packet: 7.18 s, 185,450,496 B sampled
aggregate peak RSS, 11,211,636,736 B minimum available, normal pressure, zero
swap growth through publication, no cleanup errors or remaining processes.
[Local report](../target/bumblebee-codebook-live.X64BVxJj/codebook-report.json).
Evidence covers one generated decode row in-process per arm. No checkpoint,
trained BFV, or separate-process security qualification.

**Pinned CPU wide-codebook comparison (passed).** The sole run used clean
`cd37006c72ccd1a003c4d3b79e116b73ba1d400d`, the existing publisher-attested
K/RoPE source and the same isolated `7880d561` Python/wheel binding. Verify
wheel SHA-256 `215154c77a1f45b9b060aa0227ac7a0ec3e0e885eb04f92832919cf3241b0d42`,
installed `_native.abi3.so` SHA-256
`df5dd7bd8d4f66840037913879ebdfa78c78bcab2cb0b053dfee9f929480f526`,
and installed package and checkout origins before launch. The evaluator uses
NumPy/Python only; it does not dispatch to the native quantizer or BFV provider.
Run only after independent authorization and live host/disk/exclusivity
preflight, with a new `WIDE_CLEAR_REPORT` in an existing directory:

```sh
env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 \
  "$PYTHON" -E -s -m examples.benchmarks.qwen_bumblebee_wide_rope \
    --expected-source-sha256 036ad42b96af14e6792fca23eb8aab6eebbb5b1ba976fa423883533050358c92 \
    --output "$WIDE_CLEAR_REPORT"
```

The reader rechecks config, header and selected ranges against the pin
derived during publisher attestation. It closes staging before evaluation.
For each profile the public RMSNorm gamma bound selects the smallest dyadic
step on the frozen `2^-24` to `2^16` grid covering signed codes up to
127 or 32,512 with domain slack. Both use the same binary32 INT8 weight
quantization rule, generated signed BFV limb bounds, bias rounded once in
raw projection units, and wide 16-fraction-bit coefficients. The vector path
recombines limb dots before bias and RoPE; an independent Python-integer
oracle uses unsplit activation words on all 640 signed codes per admitted
profile. The existing adaptive Q8 baseline and independent FP64 reference
are unchanged. Screens stay at 5% NRMSE, 25% maximum error/reference RMS,
and 1 percentage point NRMSE delta to Q8. At zero reference, exact zero is
required and delta is unavailable. Reports contain finite aggregate results,
exact-code counts or fixed refusal categories; no rows, codes, or private
scales. No fallback.

Admission uses the existing clear diagnostic quote: 3,741,725,288 B at launch,
including 988,097,824 B source backing within the 1,258,616,096 B staging
charge, 16 MiB CPU scratch, 318,848,328 B margin and 2 GiB reserve. Retain
2 GiB ongoing, 8 GiB sampled aggregate RSS, normal pressure and zero swap
growth through the sealed report and final monitor sample. The controller
stages the report in an owned private directory on the destination filesystem.
Only after successful handoff does it atomically link the final path without
replacement. Generated tests cover pin substitution, ties, exact zero,
signed-bound refusals, final oracle mismatch, a swap veto after the private
link, and a competing destination created at handoff. Veto leaves no public
report; the exclusive link preserves the competing file. Trained BFV remains
gated pending protected validation.

On that sole authorized run, the selected source pin matched publisher
revision `7ae557604adf67be50417f59c2c2f167def9a775`. Python 3.13.15 arm64
used the verified isolated `7880d561` wheel/native artifacts above; the
diagnostic ran from the frozen source checkout.

| Profile | Independent signed parity | NRMSE | Max error / FP64 reference RMS |
|---|---:|---:|---:|
| Fixed INT8-wide | 640/640 | 0.8529202440% | 5.0292621083% |
| Radix-255-wide | 640/640 | 0.0086379792% | 0.0544673801% |
| High-precision Q8 | Comparator | 0.0316720823% | 0.2165177930% |

Both candidates passed the unchanged 5%, 25%, and Q8-plus-1-percentage-point
screens. Elapsed time was 0.35 s. Sampled aggregate peak RSS was 81,346,560 B
and minimum available memory was 11,622,154,240 B in the serialized window
before final observation; OS max process RSS was 82,247,680 B. Live checks
passed through final sampling and handoff before the no-replace public
link. Pressure stayed normal with zero growth in swap-used and swapout
counters; no staging, cleanup errors or diagnostic processes remained.
[Local aggregate report](../target/bumblebee-wide-clear-commit.WzUO9v8z/wide-clear-report.json).
This qualifies the pinned five-row CPU arithmetic and accuracy only. No
BFV or lift work, provider, private output, or trained protocol ran.

**Five-row wide K/RoPE validation.**
Use fixed INT8-wide first on the same attested four prefill rows and one
decode row. Radix-255-wide is a separate explicit profile with no automatic
fallback. `0f87bcda9eb3a0cfefbc4d6977ee9dec58200b78` freezes the generated
source-to-row preflight: before setup, bind verified source identity,
profile and public gamma-derived dyadic scale, request/session, scheduled
phase/position, limb, weights/units, bias digest and signed bounds. Reject
out-of-domain input before accepting any row. Signed BFV dot bounds are at
most `896 × 127² = 14,451,584` per limb against the signed limit of
536,846,336. Bias is added once by the client in that lane's raw dot units
after the identity lift; both roles rotate their own ring64 share under
the checked wide certificate. The sparse generated test compares all
640 signed codes per profile, checks binding changes and rejects an invalid
final row before setup. All 116 lightweight tests passed.

`bd68413539c92b8d347e7dad7b985e6a808bc82b` adds the supervised generated
five-row fixed-INT8 control. It uses one BFV setup, the ordered row and
lane sequence, and role-local lift, bias and f16 RoPE. The resource scope
encloses the projection worker, transport sockets, role retirement,
terminal oracles and the no-replace report handoff. Lightweight tests
with stub lift endpoints checked 640 exact signed codes and unchanged
FP64/Q8 screens. The final-lane fault spent all 640 pairs, kept the four
prior K/V rows unchanged and inaccessible, and never called terminal
reconstruction or published a report. The lightweight suite passed 118 tests.

The in-memory role-only material importer does not provide a cross-process
codec or authenticated direct dealer delivery; the separated BFV child
has no raw-dot consuming mode. This control shares one process, a
test-local dealer and in-memory lift peer queues.

For existing generated framing, estimated five-row BFV traffic (one shared
setup) is 6,290,569 B fixed INT8 or 7,644,422 B radix-255. Inner lift bodies
are 1,171,840 B or 2,343,680 B for 640 or 1,280 lift pairs; outer peer
frames, handshake, readiness and provisioning are excluded. The generated
control conservatively adds 2,106,752 B for digit/contract staging,
52,623,360 B for overlapping lift provisioning (two pairs at the Rust
wire-limit allocation model), 8,388,608 B for peer buffers and 2,017,280 B
for KV generations, staged shares and terminal scratch. With 25% margin,
the increment is 81,420,000 B above the 4,203,770,088 B bounded floor:
4,285,190,088 B launch, with the same 2 GiB ongoing reserve, 8 GiB sampled
aggregate RSS cap, normal pressure and zero swap through the final sample.
These are planning allowances, not measured allocator, SEAL-pool, kernel
socket or per-role peaks. There is no cross-process provisioning charge
or trained invocation in this packet.

The two generated native cases passed at clean `bd684135` using the pinned
isolated `7880d561` wheel/native and TenSEAL 0.3.17 binding above. Replay
selector and environment:

```sh
env PLLM_TEST_BUMBLEBEE_SUPERVISED_WIDE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 \
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$PYTHON" -E -s -m pytest -v -x -o pythonpath= \
  tests/test_qwen_bumblebee_trained_key.py::test_live_generated_supervised_wide_rows
```

| Generated case | BFV reply noise, bits | Wall time | Sampled aggregate peak RSS |
|---|---|---:|---:|
| Exact | 22 / 22 / 23 / 22 / 22 | 5.145 s | 164,118,528 B |
| Final-lane rollback | 21 / 21 / 22 / 21 / 21 | 5.004 s | 164,102,144 B |

Success matched 640/640 independent signed codes and passed the FP64
screens (0.0031447145% NRMSE, 0.0071430068% max error/reference RMS;
Q8 0.3443855477% and 1.6509785119%). Reconstruction and publication
followed role and socket retirement. The fault spent all 640 one-use pairs,
preserved four prior K/V rows, and emitted no terminal row or report. Each
case transferred 6,290,569 B BFV including setup and framing and 1,171,840 B
inner lift bodies excluding peer envelopes, handshake, readiness and
provisioning. Packet wall time was 10.47 s; process high-water RSS was
164,282,368 B. Both roles and the test dealer shared one process. The live
launch, reserve and aggregate cap checks held through teardown and final
sampling, with normal pressure, no swap growth, staging, cleanup errors or
remaining processes. [Log](../target/bumblebee-five-row-live.ZmbeHRuv/native.log)
and [JUnit](../target/bumblebee-five-row-live.ZmbeHRuv/native.xml).
Generated evidence only; no checkpoint or trained BFV execution.

**Pinned trained packet (passed, fixed INT8-wide).** Use clean
`2fd1c7930fcbcf3df679415f65811af0e532b8d1`, isolated Python 3.13.15 and the
`7880d561` wheel, `_native.abi3.so`, and TenSEAL 0.3.17 pins above. Verify
artifact hashes and import origins, no competing native work, and live host
and disk admission before launch. Uses only the local
`7ae557604adf67be50417f59c2c2f167def9a775` snapshot, publisher config pin
`18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45` and
attested selected source pin
`036ad42b96af14e6792fca23eb8aab6eebbb5b1ba976fa423883533050358c92`.
The [earlier full-shard publisher attestation](../target/bumblebee-attest.Q6MbmRsK/attested.json)
establishes provenance against shard pin
`fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`;
this packet rechecks config, full header inventory and selected ranges
and closes the descriptor before BFV. The two arms share one immutable
FP32 snapshot, but preflight independent requests, sessions, row/limb
contracts and one-use material. Only fixed INT8-wide is admitted.

Run final-lane rollback first: all five replies must have positive noise,
all 640 lift pairs must be spent, four prior K/V rows must remain unchanged
and inaccessible, and roles and sockets must retire without reconstruction
or publication. Then run exact: require five positive noise budgets, 640
independent signed codes and unchanged aggregate FP64/Q8 screens after
retirement. The single aggregate report includes fault counters only after
success. Monitoring covers source staging, both arms, retirement, oracles
and private report sealing through final sample and handoff. The final
no-replace link exposes the sealed report only after that gate. Per-arm
snapshots leave diagnostics live; the final report includes success-arm
extrema even when RSS rises and headroom falls after the fault arm.

The generated floor already charges 988,097,824 B checkpoint backing and
bounded reader scratch. Add 480,768 B for immutable source arrays plus
2,221,952 B for the second arm's simultaneously resident contracts, digits,
encoded bias and quantized weights. Including 25% margin, the increment
is 3,378,400 B and the launch floor is **4,288,568,488 B**. Retain 2 GiB
ongoing reserve, 8 GiB sampled aggregate RSS cap, normal pressure and zero
swap growth. These are source-derived allowances. SEAL-pool, kernel
socket and per-role peaks remain unmeasured.
Lightweight validation: 123 passed; the single two-arm opt-in test collected.

The single prior attempt at `2fd1c793` stopped in offline snapshot
resolution, before any checkpoint payload read or either arm.
[`trained-wide.log`](../target/bumblebee-trained-wide.WjePR7VN/trained-wide.log)
records the refusal. `tests/conftest.py` isolates `XDG_CACHE_HOME`; the
resolver passes `cache_dir=None` and `local_files_only=True`. Hugging Face
then uses `HF_HUB_CACHE` ahead of `HUGGINGFACE_HUB_CACHE`, `HF_HOME` and
`XDG_CACHE_HOME`. With a full commit SHA it checks that snapshot directory
directly, without resolving a branch or downloading. Isolated subprocesses
using the actual conftest and installed resolver verified that an explicit
absolute cache resolves the generated exact revision under XDG isolation,
that an absent revision refuses, and that omitting the cache refuses under
XDG isolation. Only empty generated fixture files were used.

After independent review and separate run authorization, set `$PYTHON` to
`/Users/blairhudson/workspace/pllm/target/bumblebee-lift-7880d561.qLRhjeQz/venv/bin/python`,
`$REPORT` to a new absolute file in an existing output directory, and
`$SCRATCH` to a new absolute pytest scratch directory. Preflight in order:

1. Verify clean source pin, wheel/native/TenSEAL hashes and import origins,
   fresh output and scratch paths, disk and exclusivity.
2. Check normal pressure and available memory at least 4,288,568,488 B;
   record swap-used and swapout baselines.
3. Check the exact local snapshot layout and file sizes using metadata
   only, as below. The absolute cache root is derived from the attestation
   invocation's default cache on this host; its contents were not checked
   during the correction. If the layout is absent or different, stop.
4. Run the single selector with the same explicit cache. The in-process live
   launch check still runs before source resolution; the existing reader
   authenticates config and selected ranges before either BFV arm.

```sh
set -e
CACHE=/Users/blairhudson/.cache/huggingface/hub
REV=7ae557604adf67be50417f59c2c2f167def9a775
SNAPSHOT="$CACHE/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/$REV"
test ! -e Qwen/Qwen2.5-0.5B-Instruct
test ! -L Qwen/Qwen2.5-0.5B-Instruct
test -d "$SNAPSHOT"
test -f "$SNAPSHOT/config.json"
test -f "$SNAPSHOT/model.safetensors"
test "$(stat -L -f '%z' "$SNAPSHOT/config.json")" = 659
test "$(stat -L -f '%z' "$SNAPSHOT/model.safetensors")" = 988097824
/usr/bin/time -l env PLLM_TEST_BUMBLEBEE_PINNED_WIDE=1 \
  PLLM_BUMBLEBEE_PINNED_WIDE_REPORT="$REPORT" HF_HUB_CACHE="$CACHE" \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 \
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$PYTHON" -E -s -m pytest -q -x --tb=short -o pythonpath= \
  --basetemp "$SCRATCH" tests/test_qwen_bumblebee_trained_key.py::test_live_pinned_trained_wide_packet
```

The corrected `e0d1c981` invocation passed at clean `2fd1c793` with the
verified wheel, native and TenSEAL bindings above. The source reader
verified the attested selected digest and read 240,384 B of BF16 payload
(largest read 28,672 B), retaining 480,768 B of FP32 arrays. File-cache
residency was unmeasured.

| Trained case | Reply noise (bits) | Arm wall time | Sampled aggregate peak RSS through arm |
|---|---:|---:|---:|
| Final-lane rollback (first) | 22 / 22 / 22 / 22 / 22 | 5.082670 s | 163,397,632 B |
| Exact (second) | 22 / 22 / 22 / 22 / 22 | 5.167096 s | 188,301,312 B |

Success matched **640/640 independent signed codes** after both roles and
sockets retired. NRMSE was **0.8529202440%** and maximum error/reference RMS
**5.0292621083%** (Q8: **0.0316720823%** and **0.2165177930%**); all
unchanged FP64/Q8 screens passed. The fault spent all 640 one-use pairs,
preserved four prior K/V rows unchanged and inaccessible, retired both
roles and sockets, opened no terminal rows and published no standalone
report. Each arm transferred 6,290,569 B BFV including setup and framing,
and 1,171,840 B inner lift bodies excluding outer peer frames, handshake,
readiness and provisioning. Packet elapsed time was 10.70 s; sampled
aggregate peak RSS was 188,301,312 B and minimum available memory was
11,630,575,616 B in the serialized window before final observation.
`time -l` reported 190,332,928 B process maximum RSS. Monitoring passed
through final sampling and handoff, with normal pressure, zero swap-used
or swapout growth and no cleanup errors, staging or remaining processes.
[Aggregate report](../target/bumblebee-trained-cache.EbMhU0Mp/trained-wide-report.json) ·
[Run log](../target/bumblebee-trained-cache.EbMhU0Mp/trained-wide.log).
This qualifies only the trained layer-0 K/RoPE slice. Both roles and the
test dealer ran in one process; V rows were generated sentinels.

**Next gate: wide Q → resident wide K → raw grouped scores.** Q can reuse
the same public gamma-derived INT8 activation step and the same normalized
decode row. Its 896 output channels (14 heads × 64) do not increase the
per-lane BFV dot bound (`127 × sum(abs(weight_codes)) ≤ 14,451,584`).
Reuse the four owned packing blocks (`256+256+256+128`), lift only the
masked raw dots, add bias once on the client in each lane's dot units,
and apply f16 RoPE locally with partner indices spanning the full head
layout. Bind blocks, lanes, phase, request/session, verified source,
profile and the exact five-row K operations/cache generation. The raw-dot
contract and consumer are currently K-shaped. The bounded loader checks
Q header inventory but its K-only selected digest covers no Q payload.
Q adds 1,607,424 B BF16 (weight and bias) and 3,214,848 B if both are
retained as FP32, before Q contracts, workspace and provisioning.

Q's output step is `activation_step × Q_weight_envelope / 2^16`, with
an independently chosen public dyadic weight envelope. K's step can
differ. `SharedTensor` and role-local `SharedKVCache` already store widened
ring64 K words and a public denominator; keep K and its generated V
sentinels unchanged. `SharedComputeParty.multiply` carries the product
of Q and K denominators, so raw QK can retain independent Q/K steps by
checking each step against its own commitment. Do not relabel either
share's scale. `NativeKeyCache` explicitly refuses wide QK today; its old
Q consumer and `common_scale_qk_bound` certify BFV-to-common-scale lift,
not already-wide inputs. Require a new signed certificate *before*
provisioning: for every query head and K position compute
`sum_i(Bq[i] × Bk[i]) < 2^63` with Python integers, pairing seven Q heads
per K head. Only then may roles reuse the existing grouped broadcast,
one-use Beaver multiply and sum. The multiply exchanges masked
differences; Q and K are never reconstructed. Open only 70 scores, after
both roles retire.

**Concrete blocker:** safe BFV dots and individually safe wide words do
not prove signed ring64 accumulation, even when Q and K steps are equal.
The generated boundary proof uses gamma and input all ones, constant
weight 127, zero bias and positions 4/0. Both projections fit; one exact
64-lane score is `46,997,000,972,548,482,007,040`, which wraps ring64.
Run the source-only proof with:

```sh
python -m pytest -q tests/test_qwen_bumblebee_trained_key.py::test_generated_wide_qk_requires_its_own_signed_certificate
```

**Generated join (lightweight lifecycle passed; native lift definition
unrun).** The generated fixture starts from locally masked synthetic raw
dots, lifts all five K rows and the full 896-lane decode Q, and uses the
existing resident KV and protected multiply/sum. The Q binding commits
its independent dyadic unit and all five K operations before issuing any
endpoints or triples. A different valid Q scale produces a different
frame binding and is refused before issuing any Q endpoints. Success
matched 70/70 Python-integer grouped scores after both owners and sockets
retired; neither Q nor K was reconstructed. Truncating the last Q lift
label frame consumed all 1,536 endpoint pairs, canceled both inventories
with the reserved triple unused, preserved the five K/V rows by identity
and value, and returned no score. The lightweight lift endpoints supply
synthetic shares; the opt-in replaces them with the existing native lift.
The passing fixture uses one nonzero projection lane per K head to meet
the public score certificate; it does not establish admission for dense
K.

**Installed preflight refused.** Clean `a7574dec0f3939bd3141d27f3d340a21c0c11b66`
and the historically attested `7880d561` wheel, extension, and TenSEAL hashes
verified, but the installed Python package could not import
`signed_qk_code_bound` from `pllm.runtime.shared_attention_bounds`. Neither
case started or issued material. See the
[preflight log](../target/bumblebee-wide-qk-live.TjdCQWYu/preflight.log).
The old attestation remains valid for its original runs.

**Next authorized binding: build and install one coherent wheel.** Use a
fresh detached checkout of exact `a7574dec` for both package and tests.
The locked Maturin/PyO3 settings are unchanged from `7880d561`: release,
`extension-module` with `abi3-py311`, ARM AES runtime dispatch via the
repository Cargo config, macOS arm64 with minimum OS 11.0, and Python
symbols resolved by dynamic lookup. Old binding inspection showed
`libSystem`, `Accelerate`, and `libiconv`; the wheel does not link SEAL.
The frozen source includes later Rust changes, so the new binary needs its
own hash. The lift-only selector needs neither Torch nor TenSEAL (the
locked optional wheels were unavailable offline); historical BFV/TenSEAL
bindings above remain unchanged.

On the same arm64 host, with uv 0.13.13, the absolute Python 3.13.15
interpreter at `$ROOT/.venv/bin/python`, Rust 1.85.1 and macOS SDK 27.2,
start from the repository root after explicit slot authorization:

```sh
set -eu
ROOT=$PWD
PIN=a7574dec0f3939bd3141d27f3d340a21c0c11b66
RUN=$(mktemp -d "$ROOT/target/bumblebee-wide-qk.XXXXXXXX")
git worktree add --detach "$RUN/source" "$PIN"
cd "$RUN/source"
test "$(git rev-parse HEAD)" = "$PIN"
test -z "$(git status --porcelain --untracked-files=all)"
unset PYTHONHOME PYTHONPATH RUSTFLAGS CARGO_ENCODED_RUSTFLAGS
TOOLCHAIN=$(dirname "$(rustup which --toolchain 1.85.1 cargo)")
export PATH="$TOOLCHAIN:$PATH" RUSTC="$TOOLCHAIN/rustc"
export UV_PROJECT_ENVIRONMENT="$RUN/venv"
uv sync --offline --locked --no-build --no-install-project \
  --no-install-package torch --python "$ROOT/.venv/bin/python"
PYTHON="$RUN/venv/bin/python"
SCRATCH="$RUN/pytest"
CARGO_TARGET_DIR="$RUN/cargo" CARGO_NET_OFFLINE=true MACOSX_DEPLOYMENT_TARGET=11.0 \
  /usr/bin/timeout 600 "$RUN/venv/bin/maturin" build \
  --release --locked --offline --target aarch64-apple-darwin -j 1 \
  --interpreter "$PYTHON" --out "$RUN/cargo/wheels"
WHEEL="$RUN/cargo/wheels/pllm_run-0.1.0a2-cp311-abi3-macosx_11_0_arm64.whl"
uv pip install --offline --no-deps --python "$PYTHON" "$WHEEL"
SITE=$("$PYTHON" -E -s -c 'import sysconfig; print(sysconfig.get_path("platlib"))')
cmp python/pllm/runtime/shared_attention_bounds.py "$SITE/pllm/runtime/shared_attention_bounds.py"
shasum -a 256 "$WHEEL" "$SITE/pllm/_native.abi3.so" \
  "$SITE/pllm/runtime/shared_attention_bounds.py"
file "$SITE/pllm/_native.abi3.so"
otool -L "$SITE/pllm/_native.abi3.so"
otool -l "$SITE/pllm/_native.abi3.so" | grep -A6 LC_BUILD_VERSION
"$PYTHON" -E -s -c 'import sys; from pathlib import Path; import pllm; import pllm._native as n; import pllm.runtime.shared_attention_bounds as b; import examples.benchmarks.qwen_bumblebee_share_handoff as h; root = Path(sys.argv[1]); assert all(Path(m.__file__).is_relative_to(root) for m in (pllm, n, b)); assert Path(h.__file__).is_relative_to(Path.cwd()); assert callable(b.signed_qk_code_bound) and callable(n.generated_centered_lift_issue); print(*(m.__file__ for m in (pllm, n, b, h)), sep="\n")' "$RUN/venv"
```

Require the installed bounds SHA-256
`106070b4ede326ca39de02b2a61c37e43b4714ab0328b805b1dc01c445394dc9`
and the linkage above. Save the new wheel and binary hashes in the run
output. The installed lightweight check is
`"$PYTHON" -E -s -m pytest -q -x -o pythonpath= -p no:cacheprovider tests/test_qwen_bumblebee_trained_key.py -k test_generated_wide_qk`;
it covers signed-boundary, incompatible scale, exact output and fault
controls with stub endpoints. Verify current disk, available
headroom, normal pressure, swap usage and swapouts, and exclusivity
before build and again before test; observe through retirement and
compare final readings. No in-run per-role RSS is supplied by this test:
`time -l` reports process high-water RSS. Keep the existing two-case
selector and timeout, using the verified installed package and fresh
`$SCRATCH`:

```sh
/usr/bin/time -l env PLLM_TEST_BUMBLEBEE_WIDE_QK_LIFT=1 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 \
  NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  /usr/bin/perl -e 'alarm 120; exec @ARGV or die "exec: $!"' \
  "$PYTHON" -E -s -m pytest -q -x -o pythonpath= --basetemp "$SCRATCH" \
  tests/test_qwen_bumblebee_trained_key.py::test_live_generated_wide_qk_lift
```

After the authorized work, check the checkout and owned processes are
clean, then clean only the disposable target with
`cargo clean --target-dir "$RUN/cargo"`. Keep the test output with the new
artifact hashes. A failure stops the packet without an unchanged retry.

Per arm, estimated native lift bodies are **2,812,416 B** for
1,536 pairs (640 K + 896 Q at 1,831 B/pair). Success adds one
4,480-element triple (215,040 B of array storage across roles) and
143,360 B of masked-opening arrays across both directions; the
last-lane fault has zero multiplication traffic. Quotes omit headers,
handshake/readiness, provisioning, Python staging and allocator costs.
No BFV wire/noise is exercised; a later generated BFV integration must
bind the four Q blocks and measure positive noise on all five K and
four Q replies, alongside independent FP64 scores. This in-process
fixture does not qualify a separate-process join.

**Coherent native lift-only pass (generated, local).** Clean
`a7574dec0f3939bd3141d27f3d340a21c0c11b66`, offline locked Rust 1.85.1
`-j 1`, arm64 abi3 (macOS 11.0 minimum, SDK 27.2), installed and checked
against the detached source. SHA-256:

| Artifact | SHA-256 |
| --- | --- |
| `pllm_run-0.1.0a2-cp311-abi3-macosx_11_0_arm64.whl` | `eb42258cc0a916c2de4a15f5c34dc53b3b602c0b7103c22f6c55fbaa582dc6b8` |
| installed `pllm/_native.abi3.so` | `0c363a43b7cca0a7b71477ba0544617d04cf13f0ef24fa4109a4a2e81720b31e` |
| installed `pllm/runtime/shared_attention_bounds.py` | `106070b4ede326ca39de02b2a61c37e43b4714ab0328b805b1dc01c445394dc9` |

Five installed lightweight checks and both native arms passed. Exact:
70/70 signed scores matched after both roles and peer sockets retired;
neither Q nor K was opened. Final-Q-lane fault: all 1,536 lift pairs
spent, unused triple canceled, five prior K/V rows preserved by
identity and value, zero multiplication rounds and no score. The native
packet took 5.31 s wall at 94.56 MiB one-process maximum RSS; the build
took 162.98 s at 2.54 GiB maximum RSS (`time -l`). Host boundary
observations showed 10.66 GiB available at build entry, 11.26 GiB at
test entry, normal pressure and unchanged swap through cleanup. Per-arm
RSS and live BFV traffic were not measured. Disposable Cargo outputs,
detached checkout and pytest scratch were removed; no owned process
remained and the slot was released.
[Native log](../target/bumblebee-wide-qk.7rZAKeHn/native.log),
[binding](../target/bumblebee-wide-qk.7rZAKeHn/installed-binding.log),
[cleanup](../target/bumblebee-wide-qk.7rZAKeHn/cleanup.log).

**Generated BFV integration packet (frozen definition).** Exact
source `5e5857686dcf2feccad8edbca960126cf6ccd1f0`. Five actual masked
K replies feed the existing supervised wide K owner; four actual
masked Q block replies (256+256+256+128) feed the certified wide join.
Both paths lift role-local raw residues before local f16 RoPE, with
bias added only on the client share. Q cohort headers bind the join
operation, decode position/phase and lane interval. K completes before
Q; lift inputs are ordered and one-use. The public INT8 input scale is
1/4; independent Q and K output units are 2^-24 and 2^-25. Sparse
projection weights keep every output lane live (no zero multiplier);
the maximum raw-dot bound is 23,876 for either matrix and the maximum
of the 70 signed score certificates is 5,852,409,917,617,455,134,
below 2^63. These are public pre-provisioning certificates for this
fixture, not dense or checkpoint admission.

Measure actual BFV reply noise on all nine replies (strictly positive)
in both arms. Require 70/70 exact signed scores plus an independent
FP64 comparison after retirement (NRMSE ≤1%, max error/reference RMS
≤5%, generated raw-score screens). Lightweight sparse success measured
0.0002931% and 0.0008626%, respectively, using stub lift endpoints.
Late final-Q-lane fault must spend all 1,536 pairs, cancel the triple,
preserve all five resident K/V rows and withhold scores; the report
may carry only fault/traffic/resource counters. Both roles and the
test-only dealer share one process. 131 lightweight checks passed;
both native cases collected. No checkpoint, trained QK/V or
separate-process custody is exercised.

Estimated per arm: 6,290,569 B K + 5,498,152 B Q = 11,788,721 B BFV
including setup/framing/ack; 2,812,416 B inner lift frames on success
and at most that on fault, plus up to 143,360 B masked-opening array
bodies on success only. Excludes peer envelopes, readiness, and
provisioning transport. The launch floor is 4,788,506,568 B: the
supervised K floor plus 320 MiB for Q packing including SEAL slack
and 64 MiB for Q/score staging, with 25% margin on the increment.
This is an admission estimate. Retain the 2 GiB ongoing reserve,
8 GiB sampled aggregate RSS cap, normal pressure and zero swap
growth; observe through teardown, terminal verification and report
handoff. Q and K run sequentially; per-role RSS and SEAL allocator
peaks are not observable here.

After slot authorization, use a clean checkout of the exact source
above and the isolated Python 3.13.15 installation from the coherent
lift-only pass. Its wheel archive was cleaned. Use the offline cached
TenSEAL 0.3.17 distribution solely as a source for an owned dependency
directory with the `tenseal` package and its three pinned binaries.
No `.pth`, workspace site root, or change to the retained isolated
installation. From the clean checkout, set `ROOT` to the absolute main
workspace, `PYTHON` to the absolute retained isolated interpreter,
and `SCRATCH` and `JUNIT` to fresh absolute paths. With
`BINDING_ONLY=1`, the exact launcher checks paths and hashes without
importing PLLM or TenSEAL or starting pytest; with `BINDING_ONLY=0`
it also checks real imports and required APIs before running pytest.

```sh
set -eu
test "$(git rev-parse HEAD)" = 5e5857686dcf2feccad8edbca960126cf6ccd1f0
test -z "$(git status --porcelain --untracked-files=all)"
unset PYTHONHOME PYTHONPATH
SITE=$("$PYTHON" -E -s -c 'import sysconfig; print(sysconfig.get_path("platlib"))')
WORKSPACE_SITE="$ROOT/.venv/lib/python3.13/site-packages"
TEN_CACHE="$(uv cache dir)/wheels-v7/pypi/tenseal/0.3.17-cp313-cp313-macosx_14_0_arm64"
TEN_ONLY=$(mktemp -d "$ROOT/target/bumblebee-tenseal-only.XXXXXXXX")
trap 'rm -r "$TEN_ONLY"' EXIT
cp -R "$TEN_CACHE/tenseal" "$TEN_ONLY/"
cp "$TEN_CACHE/_sealapi_cpp.cpython-313-darwin.so" \
  "$TEN_CACHE/_tenseal_cpp.cpython-313-darwin.so" "$TEN_CACHE/libtenseal.dylib" "$TEN_ONLY/"
test -z "$(find "$TEN_ONLY" -type l -print)"
/usr/bin/time -l env PLLM_TEST_BUMBLEBEE_WIDE_QK_BFV=1 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 \
  NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  SITE="$SITE" WORKSPACE_SITE="$WORKSPACE_SITE" TEN_ONLY="$TEN_ONLY" BINDING_ONLY="${BINDING_ONLY:-1}" \
  /usr/bin/perl -e 'alarm 120; exec @ARGV or die "exec: $!"' \
  "$PYTHON" -E -s -c '
import hashlib, importlib, os, runpy, sys
from importlib.machinery import PathFinder
from pathlib import Path

site, workspace, ten = (Path(os.environ[n]).resolve() for n in ("SITE", "WORKSPACE_SITE", "TEN_ONLY"))
source = Path.cwd()
assert site.is_relative_to(Path(sys.prefix).resolve())
assert not any(Path(p).resolve().is_relative_to(workspace) for p in sys.path)
assert [p for p in sys.path if PathFinder.find_spec("pllm", [p])] == [str(site)]
assert not PathFinder.find_spec("tenseal")
sys.path.append(str(ten))

def origin(name, root, search=None):
    spec = PathFinder.find_spec(name, search)
    assert spec is not None and spec.origin is not None, name
    path = Path(spec.origin).resolve()
    assert path.is_relative_to(root), (name, path)
    print(name, path, flush=True)
    return path

def package(name, root, search=None):
    lookup = name if search is None else name.rsplit(".", 1)[-1]
    spec = PathFinder.find_spec(lookup, search)
    assert spec is not None and spec.submodule_search_locations, name
    paths = [Path(path).resolve() for path in spec.submodule_search_locations]
    assert all(path.is_relative_to(root) for path in paths), (name, paths)
    if spec.origin is not None:
        origin(name, root, search)
    else:
        print(name, paths, flush=True)
    return list(map(str, paths))

def pin(path, expected):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    assert actual == expected, (path, actual)
    print(actual, path, flush=True)

pllm = package("pllm", site)
runtime = package("pllm.runtime", site, pllm)
pin(origin("pllm._native", site, pllm), "0c363a43b7cca0a7b71477ba0544617d04cf13f0ef24fa4109a4a2e81720b31e")
pin(origin("pllm.runtime.shared_attention_bounds", site, runtime), "106070b4ede326ca39de02b2a61c37e43b4714ab0328b805b1dc01c445394dc9")
origin("pllm.runtime.coefficient_repacking", site, runtime)
tenseal = package("tenseal", ten)
origin("tenseal.sealapi", ten, tenseal)
pin(origin("_sealapi_cpp", ten), "218c23e6ce1291f5ef91f5db35be19fe6dbe901132366732acdb8895bde51b14")
pin(origin("_tenseal_cpp", ten), "56aa375311ac47ee34c47296f8ccb372b79f42180827f1faee5166d8a4de81f7")
pin(ten / "libtenseal.dylib", "307ceeb8c0f88e9f67fb29526eb14bb05f86721fb83a7c206463b0a19e28b313")
examples = package("examples", source)
benchmarks = package("examples.benchmarks", source, examples)
for name in ("trained_key", "wide_rope", "share_handoff", "coefficient_pair"):
    origin(f"examples.benchmarks.qwen_bumblebee_{name}", source, benchmarks)
for name in ("trained_key", "query_rope"):
    origin(f"test_qwen_bumblebee_{name}", source, [str(source / "tests")])

binding_only = os.environ["BINDING_ONLY"]
assert binding_only in {"0", "1"}
if binding_only == "1":
    assert not {"pllm", "pllm._native", "tenseal", "_sealapi_cpp", "_tenseal_cpp"} & sys.modules.keys()
    print("Binding-only preflight passed; no PLLM or TenSEAL imports.")
else:
    for name, root in (
        ("pllm", site), ("pllm._native", site),
        ("pllm.runtime.shared_attention_bounds", site), ("pllm.runtime.coefficient_repacking", site),
        ("tenseal", ten), ("tenseal.sealapi", ten), ("_sealapi_cpp", ten), ("_tenseal_cpp", ten),
    ):
        module = importlib.import_module(name)
        assert Path(module.__file__).resolve().is_relative_to(root), (name, module.__file__)
    assert sys.modules["tenseal"].__version__ == "0.3.17"
    assert callable(sys.modules["pllm.runtime.shared_attention_bounds"].signed_qk_code_bound)
    assert callable(sys.modules["pllm.runtime.coefficient_repacking"].pack_lwes_owned)
    for symbol in ("generated_centered_lift_issue", "coefficient_repacking_extract",
                   "coefficient_repacking_embed", "coefficient_repacking_divide"):
        assert callable(getattr(sys.modules["pllm._native"], symbol))
    runpy.run_module("pytest", run_name="__main__", alter_sys=True)
' -q -x -o pythonpath= --basetemp "$SCRATCH" \
  --junitxml "$JUNIT" tests/test_qwen_bumblebee_trained_key.py::test_live_generated_bfv_wide_qk
```

Binding-only evidence: the documented launcher passed from detached
`5e585768`, resolving fixture files from that checkout, PLLM from the
isolated installation, and TenSEAL from the owned directory. All five
SHA-256 pins matched. Injecting the old workspace site root into
`sys.path` failed before either package loaded. The checks produced no
pytest scratch or JUnit file.
[Binding log](../target/bumblebee-bfv-binding.18ovnpz9/binding-only.log),
[rejection log](../target/bumblebee-bfv-binding.18ovnpz9/rejection.log).
Actual binary loads and the two native cases await slot authorization.

**Generated sparse BFV wide-QK native pass (local).** The single
authorized `5e585768`/`fd94428e` run passed both cases (23.89 s wall).
The success arm matched 70/70 independent signed scores after both
roles and sockets retired, opening neither Q nor K; FP64 NRMSE was
0.0002931%, and max error/reference RMS was 0.0008626%. The final-Q-lane
fault spent all 1,536 lift pairs, canceled the unused triple, performed
zero score multiplications, preserved five resident K/V rows by
identity and value, and withheld the score result. Only fault counters
were published. The success arm also spent 1,536 pairs.

| Arm | K reply noise (bits) | Q reply noise (bits) | Case wall | Sampled aggregate peak RSS |
| --- | --- | --- | ---: | ---: |
| Success | 22/22/21/21/22 | 22/22/22/22 | 11.458 s | 197.61 MiB |
| Final Q lane | 22/22/22/22/22 | 22/22/22/22 | 11.393 s | 222.97 MiB |

Each arm used 6,290,569 B K and 5,498,152 B Q fixed framed BFV
transport (K from completed telemetry; Q from completed sends and
fixed frame sizes, not a packet capture); 2,812,416 B of inner lift
payloads were counted at send. BFV includes setup/framing and the Q
ack; inner lift excludes peer envelopes and provisioning. Score
masked-opening traffic was not counted. RSS covers both roles in one
process; serialized samples precede the final observation. Packet max
RSS was 223.67 MiB. Entry headroom was 11,565,596,672 B with 50 GiB
disk free; minimum sampled headroom was 11,475,173,376 B on success
and 11,519,131,648 B on fault. Pressure was normal, with zero growth
in swap usage and swapouts through handoff. Both report scopes showed
no cleanup errors. Checkout, TenSEAL directory, pytest scratch and
owned processes were gone before slot release.
[Native log](../target/bumblebee-bfv-wide-qk-live.xzH7tjqj/native.log),
[JUnit](../target/bumblebee-bfv-wide-qk-live.xzH7tjqj/native.xml),
[exact report](../target/bumblebee-bfv-wide-qk-live.xzH7tjqj/exact-report.json),
[fault counters](../target/bumblebee-bfv-wide-qk-live.xzH7tjqj/fault-counters.json),
[cleanup](../target/bumblebee-bfv-wide-qk-live.xzH7tjqj/cleanup.log).

**Dense signed-admission reference (clear generated only).** The
existing public box certificate gives `D_i = 127 sum_j |w_ij|` for a
fixed INT8 raw dot. Require `2 D_i < p` before BFV; add the public-bound
client bias only after the identity lift. For each f16 RoPE lane,
bound the two scaled terms by `|diag_i|(D_i+|bias_i|)` and
`|cross_i|(D_partner+|bias_partner|)`; reject any lane outside signed
ring64. Q and K each derive their own dyadic unit from the public
RMSNorm activation bound and their matrix's per-output weight scales.
K's unit stays fixed across the five rows; the score unit is the
product of Q and K units. For each of 14 Q heads and five K rows,
certify the sum of the 64 products of absolute lane bounds against
`2^63-1`, using K head `h // 7`. These planning checks run before
issuing lift endpoints or triples; a small observed score never
overrides a refusal.

The generated dense fixture has 896 nonzero codes per output row.
Its maximum raw bound is 14,451,584 for both projections, which fits
BFV; Q/K units are `2^-24`/`2^-25`. The f16 score certificate refuses:
the largest of the 70 unshifted box sums is
68,832,144,284,922,121,445,607,912 (signed 87 bits). The frozen clear
positive control applies signed floor to *both* f16 words at shift
16 before multiplying. With `D = 2^16`, `|floor(x/D)| ≤ ceil(B/D)`
for `|x| ≤ B` including negative nonmultiples. Its largest signed
score bound is 16,026,233,563,971,915; all 70 scores match the signed
integer oracle, with 0.06274% FP64 NRMSE and 0.10340% max error/RMS.
This fixture exercises a dense worst-case certificate; its observed
accuracy is generated-only and is not a trained quantization choice.
132 lightweight BumbleBee tests passed.

| Candidate | Exact signed contract and accuracy | Online cost and reusable primitives |
| --- | --- | --- |
| Protected floor before QK | `x' = floor(x / D)` with new unit `D u`, including negatives; neither share can shift independently. For shifts `Dq,Dk`, bound added score error in original code units by `sum [Bq(Dk-1) + Bk(Dq-1) + (Dq-1)(Dk-1)]`, then multiply by `uq uk`. Require each original lane's strict `< 2^62` gap, supported scale divisibility, and all 70 shifted bounds. Verify against the unshifted exact score and FP64; floor adds directional bias. | Existing `SharedComputeParty.truncate_exact`: one masked opening plus `b-1` Beaver carry exchanges per `b`-bit shift. For 1,536 distinct lanes and `b=16` on both sides: 761,856 B opening array bodies, excluding headers, readiness, one-use preprocessing delivery and unchanged QK multiply. Up to 16 exchanges per independently shifted cohort (five K commits then Q if sequential). Optional FSS lowbits/exact highbits uses `2+(b-low_bits)` exchanges but needs separate key/bit-conversion admission. Existing garbled shared-rescale descriptor stops at 32 bits and cannot accept these wide lanes as-is. |
| Widen before multiplying | Secure, exact signed extension of the *reconstructed value* from ring64 to ring128 without opening it; extending local words independently loses carry and sign. Multiply/sum modulo `2^128`, certify the signed sum against `2^127-1`, then interpret terminal words as signed; original f16 precision and units are retained. | Ideal ring128 Beaver score step: one exchange, 286,720 B opening bodies for `14×5×64` products, plus unpriced secure extension/carry and preprocessing. Current shared tensor, triple and opening APIs are ring64; no compatible widening and ring128 multiply path found. Ring64 multiplication followed by widening cannot recover high bits. |

If direct f16 is refused on pinned matrices, first price the existing
exact-floor path using separately predeclared Q/K shifts, rather than
adopting shift 16 from generated data. A separately named lower
public RoPE-coefficient precision can also be screened on CPU; it
adds no peer round but changes the rotation itself. Neither option
may run as an implicit fallback. Require generated protected exact
parity, one-use and late-fault checks before a trained retry.

**Pinned CPU-only Q+K audit.**
[`qwen_bumblebee_clear_qk.py`](../examples/benchmarks/qwen_bumblebee_clear_qk.py)
uses the existing bounded descriptor reader at exact
`7ae557604adf67be50417f59c2c2f167def9a775`. It verifies both publisher
hashes above and all 290 BF16 inventory entries, and retains file
identity through reads. After admission, exact lookup uses only the
explicit `--cache-root` and the exact revision directory under
`models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/`, reading `config.json` and
`model.safetensors`. Those entries must be regular files or ordinary
relative Hugging Face links to regular hexadecimal-named blobs in
that repository. Lookup does not enumerate entries, read cache metadata,
or consult the checkout or Hub. The full-shard hash and selected reads use
the same descriptor. Config uses a bounded nonblocking open of the selected
target, with regular-file and identity checks before reading and descriptor
and membership checks before hashing and parsing the same bytes.
The selected payload is 1,847,808 B: five
`TOKENS` embedding rows, layer-0 input norm, K `128×896`/128 and Q
`896×896`/896 weights/biases, with at most 28,672 B per tensor read.
The distinct `pllm.bumblebee.layer0-qk.source.v1` SHA-256 includes
model, revision, config, exact header and ordered
offset/length/payload records (embeddings, norm, K weight/bias,
then Q weight/bias). The K-only digest cannot authorize Q. The first
audit derives the Q+K commitment from publisher-authenticated bytes;
when an independently obtained *Q+K* range pin is available,
`--expected-qk-source-sha256` also checks it before evaluation.

The reader closes before CPU evaluation. The schedule digest binds
that commitment to fixed INT8, the agreed token/position rows
(prefill 0–3, decode 4), cache generation five and the explicit
shift-16 comparison. Q and K derive separate public dyadic units;
all five K rows use one K unit. For both `int8-wide-f16` and
`int8-wide-f16-floor16`, check BFV raw-dot and wide-lane admission,
1,536 signed projection codes and 70 independent signed scores.
The shift profile additionally requires the strict exact-truncation
gap and inverse-scale divisibility. An arbitrary-precision CPU score
can still be evaluated when ring64 refuses; its observed magnitude
never upgrades that refusal. Compare each profile to an independent
FP64 raw GQA oracle using original BF16 weights/biases and the same
normalized rows (NRMSE ≤1%; max error/reference RMS ≤5%; exact zero
when reference RMS is zero). Separately bound the shift's increment
against the unshifted integer score. The report publishes only
commitments, public certificate maxima/counts, parity counts,
aggregate errors and resource counters. Provider/peer/truncation
execution is excluded. The shift quote is 1,536 one-use mask
elements, 23,040 one-use carry products, 16 exchanges per cohort,
and 761,856 B of opening array bodies both directions; envelopes and
material delivery are excluded. Shift 16 is an explicit comparison,
not a fallback or an admitted trained setting.

Keep the live monitor and deferred no-replace publication through
final handoff. Entry floor: the
3,741,725,288 B CPU diagnostic floor plus 40 MiB (32 MiB incremental
Q staging/FP64 workspace plus 25% margin), or 3,783,668,328 B, with
the existing 2 GiB ongoing reserve, 8 GiB sampled cap, normal pressure
and zero swap growth. Generated controls cover independently
constructed range commitments, missing/swapped inventory entries,
invalid ranges, shard-pin/K-only-pin rejection, same-shape Q payload
substitution with real generated-shard hashing, last-Q-read mutation,
descriptor retirement before evaluation, and late oracle/resource
vetoes that leave no report or staging path. The generated sparse and
dense CPU controls exercise direct ring64 acceptance and refusal,
respectively, with exact-floor parity on both. The focused lightweight
suite also exercises checkout shadowing, malformed ignored metadata,
absent revision, and escaped snapshot/member/blob links. FIFO and regular-file
replacement at open are refused before content reads; a membership change
after reading also closes the descriptor and leaves no report. The suite
passed 154 tests; seven opt-in native tests were skipped.

From the frozen clean checkout, use an explicit absolute local
`CACHE`, verified isolated `PYTHON`, and fresh `REPORT` in an existing
directory. Run only in a separately authorized window. On refusal
or environmental failure, retain the reason and stop.

```sh
env -u PYTHONHOME -u PYTHONPATH -u HF_HUB_CACHE \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 \
  NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 \
  "$PYTHON" -E -s -m examples.benchmarks.qwen_bumblebee_clear_qk \
  --cache-root "$CACHE" --output "$REPORT"
```

**Pinned CPU result (both profiles refused).** The single authorized clean
`c25177371b1d60150d926dca7d3991fa1c61302a` attempt used the verified isolated
`a7574dec` installation and exact offline cache. Publisher verification
authenticated 988,097,824 shard bytes; bounded staging read 1,847,808 selected
tensor bytes. The distinct Q+K commitment was
`4da7b571b393b322e759e7be0337fc85c4427fd4b63b1e7241825526de7acdad`,
and the schedule digest was
`17561b83e60672a3b7e194dfbc95d475d9de4d45f84afb0c5de27b231233bb8b`.
CPU comparisons matched 1,536/1,536 signed projection codes and 70/70
independent signed scores per profile. Raw BFV bounds were Q **4,485,386**
and K **4,397,375** under modulus **1,073,692,673**; both fit signed no-wrap.
This is a certificate without BFV ciphertext evaluation.

| Profile | Maximum signed score box | Ring64 scores certified | FP64 NRMSE | Max error / reference RMS | Refusal |
|---|---:|---:|---:|---:|---|
| INT8-wide-f16 | 62,331,976,068,789,534,766,009 | 0/70 | 16.2534409167% | 56.7186536621% | Ring64 and FP64 |
| INT8-wide-f16-floor16 | 14,512,823,466,946 | 70/70 | 16.2562357486% | 56.7490255918% | FP64 |

Floor16 passed the strict signed gap, unit divisibility and signed-floor
oracle. Maximum observed floor-only score delta was 1.1898051677 in real
score units (certified ≤908.8142721); FP64 NRMSE changed by only +0.002795
percentage points and max error/RMS by +0.030372 points. Those aggregate
differences are not the NRMSE of the shift error vector. The 1%/5% screens
reject both profiles before any protected material is issued.

[Exact aggregate report](../target/bumblebee-clear-qk-live.S8riOI8V/report.json)
SHA-256 `e6b02cc3b323e19bfda9daa9a626111abdcbd5f1d227641c8b30c2645d1815e7`;
[run log](../target/bumblebee-clear-qk-live.S8riOI8V/audit.log),
[preflight](../target/bumblebee-clear-qk-live.S8riOI8V/preflight.log),
[cleanup](../target/bumblebee-clear-qk-live.S8riOI8V/cleanup.log).
Wall time 0.69 s; sampled owned-controller aggregate RSS 96,632,832 B before
final observation (`time -l` process maximum 96,665,600 B). Entry headroom
11,646,222,336 B exceeded 3,783,668,328 B; monitored minimum 11,396,186,112 B.
Pressure stayed normal and swap-used and Mach swapouts did not grow through
handoff and cleanup. No monitor/cleanup errors, staged report directory or
audit process remained; the owned checkout was removed and slot released.

**Generated precision attribution.** K-only projection error is normalized
by K's own RMS (pinned fixed INT8: 0.852920% NRMSE, 5.029262% max/RMS under
its K-specific screens). Grouped score error is normalized by the RMS of
the 70 reference dot products. For each dot it includes `Δq·k + q·Δk +
Δq·Δk`; small K-row error alone gives no bound relative to a possibly
small score RMS. The pinned aggregate rules out floor16 as the main error
source but does not identify Q/K activation, weights, bias or f16 RoPE
individually.

The generated dense control uses the same full geometry with seed 144,
fixed RMSNorm-domain codebooks and non-grid weights. It changes Q then K
for each stage (activation, per-output weight, bias, f16 RoPE), using the
original FP64 scores and RMS throughout. Ordered delta vectors telescope;
their norms need not add. For fixed INT8 the Q/K delta NRMSEs were
13.69269%/16.58089% for activation, 0.96092%/0.83786% for weight,
0.01364%/0.01777% for bias, and 0.00173%/0.00176% for f16 RoPE.
With radix-255 for both activations, the activation-only experiment
(FP64 weights/bias/RoPE) was 0.09418% NRMSE / 0.19947% max/RMS; the Q/K
weight deltas were 0.96309%/0.85284%, putting the complete profile above
the NRMSE screen even before floor. These are generated attributions,
not estimates of the pinned error split. The earlier dense control used
grid-aligned activations/weights and primarily tested accumulator bounds.

All generated profiles matched 1,536 projection / 70 score codes and
certified the per-limb raw BFV bounds (Q 4,259,072; K 4,174,998, under the
same modulus). The smallest symmetric signed-floor shift certifying all
70 scores for each profile is below; the next smaller shift fails at
least one box, while shift 24 worsens accuracy. The mixed profiles improve
one side but leave the other side's activation error.

| Q / K activation | Symmetric shift | Max signed score box | NRMSE / max error-RMS | Extra BFV query/reply estimate | Extra inner lift / pairs | Floor opening bodies / carry products |
|---|---:|---:|---:|---:|---:|---:|
| INT8 / INT8 | 9 | 2,466,261,708,286,363,883 | 17.91684% / 45.03098% | 0 | 0 | 417,792 B / 12,288 |
| INT8 / radix-255 | 13 | 2,466,261,801,574,498,799 | 13.82602% / 38.02675% | ≈1,353,845 B | 1,171,840 B / 640 | 614,400 B / 18,432 |
| radix-255 / INT8 | 13 | 2,466,261,835,518,898,404 | 16.32085% / 46.31760% | ≈676,330 B | 1,640,576 B / 896 | 614,400 B / 18,432 |
| radix-255 / radix-255 | 17 | 2,466,261,753,652,859,659 | 1.22222% / 2.72005% | ≈2,030,175 B | 2,812,416 B / 1,536 | 811,008 B / 24,576 |

BFV increments price one more query/reply per K row (using the measured
radix decode increment) or one more four-reply Q cohort (using fixed-INT8
four-block framing). They assume setup reuse and exclude new limb-tag
header changes; the Q adapter does not yet support radix limbs. Each BFV
reply needs its own noise measurement. Inner frames exclude peer envelopes
and provisioning. Floor costs include 1,536 fresh masks and `b` exchanges
per shifted cohort, plus the unchanged QK multiplication. None of these
generated profiles pass both score screens.

**Generated radix-255 activation and weight reference.** The seed-144
control now includes a separate two-by-two profile. Each activation gets
two balanced signed digits; per-output binary32 weight scales map weights
to 32,512 signed magnitude before the same split. For each of the four
digit dots, model BFV reduction and signed centering before weighting by
`1, 255, 255, 255²`. Compare the recombined dot to the exact unsplit
integer dot, then add bias once and compare all 1,536 signed RoPE codes
to the scalar projection oracle. The original FP64 weights, bias and
trigonometric rotation provide a separate score oracle. K weights and
bias are scaled by exactly 1/2 for this generated arm to exercise
independent Q/K units `2^-41` and `2^-42`, keeping one K unit for all five
rows and scaling the FP64 reference by the same factor.

| Certificate maximum | Q | K |
|---|---:|---:|
| BFV dot, low weight digit, either activation digit | 7,670,165 | 7,666,609 |
| BFV dot, high weight digit, either activation digit | 4,274,566 | 4,189,984 |
| Recombined raw dot | 279,089,542,912 | 273,507,655,168 |
| Recombined wide RoPE lane | 8,710,004,565,600,034 | 8,815,537,166,622,847 |

Every digit bound is below the signed BFV half-modulus. The shape-only
bound is `896*127*127 = 14,451,584` per digit dot. The recombined bound
uses `32,512 * sum(abs(full weight codes))` after establishing exact
digit decomposition. Both rotated maxima leave the strict `<2^62`
protected truncation gap. All profiles below matched all 70 exact signed
scores (`divmod` oracle, including negative nonmultiples).

| Two-by-two profile | Maximum score box | Ring64 certificates | FP64 NRMSE / max error-RMS |
|---|---:|---:|---:|
| Unshifted | 2,776,864,186,941,117,871,211,883,585,900,469 | 0/70 | 0.093170% / 0.202159% |
| Signed floor24 | 9,865,403,405,699,670,786 | 14/70 | 0.093127% / 0.202163% |
| Signed floor25 | 2,466,350,858,497,896,825 | 70/70 | **0.093155% / 0.202374%** |

Floor25 is the smallest symmetric shift certified here and passes both
unchanged 1%/5% screens. Negative limbs/carry, signed BFV and wide overflow,
wrong unit, strict gap and insufficient-score-certificate controls are
covered. One-limb fixed INT8 and activation-only radix-255 remain explicit
controls; the pinned fixed INT8 refusals above are unchanged.

| Cost for direct two-by-two protected implementation | Estimate |
|---|---|
| BFV ciphertexts / packing | 12 activation queries with weight-digit reuse and 36 masked replies (20 K, 16 Q), versus 6/9 fixed INT8 and 12/18 radix activations alone. Dot/pack evaluation count is four times fixed INT8. |
| BFV traffic | About 16.25 MB total at existing framing: 11.79 MB fixed INT8 + 2.03 MB activation limbs + 2.44 MB for 18 extra replies. Assumes same setup and encrypted-query reuse, before new limb tags or extra readiness frames. |
| Reply noise | No noise measured here. Separate digit evaluations do not multiply ciphertexts by `255` or `255²` before decrypting, but differing digit magnitudes and dense accumulation change noise. Measure positive budget on all 36 replies; sparse 21–22 bits is not a dense noise bound. |
| One-use centered lift | 6,144 independent pairs for 1,536 lanes, 4,608 more than fixed INT8 and 3,072 more than activation-only. At 1,831 B/pair: 11,249,664 B inner frames, before peer envelopes and material delivery. |
| Protected floor25 | On recombined values only: 1,536 one-use masks, 36,864 Beaver carry products, 25 exchanges per shifted cohort, 1,204,224 B masked opening bodies. |
| Protected grouped multiply | Unchanged: 4,480 Beaver products in one exchange, 143,360 B opening bodies on success. |

Next feasible measurement: a separately authorized pinned CPU-only
two-by-two score audit using the existing authenticated Q+K selection
and unchanged FP64 screens, reporting only aggregate component errors,
per-limb/recombined bounds and certified shift counts. That determines
whether the added precision is worth a generated BFV adapter; if so,
qualify one generated block's four signed replies, order/one-use and
noise before the full protected join. No pinned pass is inferred.

**Frozen pinned radix CPU comparison.** Executable source and
generated regressions: `b583482c4ced4796f9b976fa1160b315b141844e`.
Use the same absolute exact-revision cache and whole-file publisher pins;
require the independently recorded Q+K selection commitment below.
The existing bounded reader stages the same **1,847,808 tensor bytes**,
with at most **28,672 B** per tensor read, and closes the authenticated
descriptor before either CPU comparison. Source and schedule commitments
bind unchanged normalized prefill 0–3 and decode 4 to the explicit
radix-255 activation-and-weight profile and the two fixed shifts.
No synthetic K rescaling, adaptive shift selection or fallback.

The unchanged INT8 direct and floor16 controls retain their own raw BFV,
ring64 and accuracy results. The radix comparison checks all four signed
limb dots against the BFV modulus, exact recombination against the unsplit
dot, and wide RoPE lanes against independent signed projection codes.
Floor24 and floor25 each require inverse-unit divisibility and strict
`<2^62` lane bounds, then compare 70 integer scores to a scalar floor
oracle and certify each score box for ring64. The independent FP64
reference uses the original pinned weights, bias and trigonometry.
Each floor reports its own certificate count, status and 1%/5% screens;
a refusal does not select the other profile. Report only commitments,
certificate maxima/counts, aggregate error metrics, and resource
counters; Q and K units remain separate internally, with neither units
nor private arrays included in the report. Protected truncation is a
quote only: 1,536 masks per arm, 35,328/36,864 carry products and
1,155,072/1,204,224 B opening bodies for floor24/floor25, respectively.

Extra checkpoint staging: **0 B**. Incremental CPU scratch quote:
**39,583,744 B** (`48 * 896²` bytes for six 8-byte equivalents of the
largest matrix while processing one projection at a time, plus 1 MiB
for lane/score arrays, bounds and attribution vectors). Add **9,895,936 B**
margin (25%) to price launch at **3,833,148,008 B**. This is an entry
estimate, not measured RSS. Retain 2 GiB ongoing reserve, 8 GiB sampled
aggregate cap, normal pressure, zero growth of swap-used and swapouts,
descriptor retirement, final monitor handoff and atomic no-replace
publication. Assert a fresh report destination and disk headroom; stop
on preflight/runtime failure. The focused suite passed **168** tests,
with seven opt-in native tests skipped. Generated cases cover fixed
shift outcomes, CLI pin enforcement, same-descriptor retirement, bad
inventory/ranges, K-only and shard pin rejection, mutation, and
publication veto even after evaluation.

Proposed independent review: compare only the three-file executable/test
diff from `07c15c10` to the frozen source. Check that the new mode
requires an independent Q+K pin, invokes the unchanged exact-cache
reader and retirement/publication seams, leaves legacy mode unchanged,
and binds fixed shifts, separate units/certificates, aggregate-only
reporting and the added CPU quote. Before a separately authorized run,
check exclusive admission, disk, live availability, pressure and
baseline swap. Use a clean detached checkout at the frozen source,
verified retained `a7574dec` isolated Python, explicit absolute `CACHE`
and fresh absolute `REPORT` in an existing owned directory. This command
checks import origins without resolving any checkpoint paths, then runs
one CPU audit:

```sh
(
  set -eu
  unset PYTHONHOME PYTHONPATH HF_HUB_CACHE
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
  export NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1
  "$PYTHON" -E -s -c '
from pathlib import Path
import sys, sysconfig
import numpy, pllm
from examples.benchmarks import qwen_bumblebee_clear_qk as audit
from examples.benchmarks import qwen_bumblebee_qk_precision as precision
assert sys.prefix != sys.base_prefix and sys.version_info[:2] == (3, 13)
site = Path(sysconfig.get_path("purelib")).resolve()
assert site.is_relative_to(Path(sys.prefix).resolve())
for module in (numpy, pllm):
    assert Path(module.__file__).resolve().is_relative_to(site)
for module in (audit, precision):
    assert Path(module.__file__).resolve().parent == Path.cwd() / "examples/benchmarks"
assert audit.resource_quote(radix=True)["launch_available_bytes"] == 3_833_148_008
'
  "$PYTHON" -E -s -m examples.benchmarks.qwen_bumblebee_clear_qk \
    --cache-root "$CACHE" --output "$REPORT" --radix255-activation-weight \
    --expected-qk-source-sha256 4da7b571b393b322e759e7be0337fc85c4427fd4b63b1e7241825526de7acdad
)
```

**Pinned radix CPU result (both floors passed).** One authorized attempt
used clean `b583482c` and the `b50dc146` invocation. Publisher verification
authenticated 988,097,824 shard bytes; the distinct Q+K selection matched
the invocation pin and the radix schedule digest was
`f466805de34334c17093e4fda52b5d725eef2a3d75f35eb8e54059f465fd68d6`.
Both arms matched 1,536/1,536 signed projection codes and 70/70 independent
signed-floor scores, passed scale divisibility and the strict signed gap,
and certified every score for ring64. The four limb dots fit the signed
BFV modulus 1,073,692,673: low/high weight-digit maxima for either
activation digit were 7,705,090 / 4,504,563 for Q and
7,620,762 / 4,413,250 for K. Recombination matched the full-word dot
oracle (Q/K bounds 294,038,983,168 / 288,262,771,200); independent signed
wide-lane maxima were 10,867,475,408,444,356 / 7,208,712,385,997,759.

| Floor | Maximum signed score bound | Ring64 | FP64 NRMSE | Max error / reference RMS |
|---|---:|---:|---:|---:|
| 24 | 951,122,445,837,971,256 | 70/70 | 0.01654153% | 0.05879033% |
| 25 | 237,780,613,597,563,075 | 70/70 | 0.01656341% | 0.05888705% |

INT8 direct again refused ring64 (0/70) and FP64 (16.25344092% NRMSE,
56.71865366% max/RMS); INT8 floor16 certified 70/70 but refused FP64
(16.25623575%, 56.74902559%). Neither refusal selected a fallback.

[Aggregate report](../target/bumblebee-clear-qk-radix-live.IXOHEo6y/report.json)
SHA-256 `6560696e2a929ad06cb0236ee51e2bfee3a0beb1a353ffd236c748a2f7015500`.
[Preflight](../target/bumblebee-clear-qk-radix-live.IXOHEo6y/preflight.log)
showed no competing workload, 49 GiB free disk and 11,681,021,952 B
available versus the 3,833,148,008 B launch gate. The report recorded
122,028,032 B sampled owned aggregate peak RSS and 11,270,930,432 B
minimum available before the final observation. Pressure stayed normal
with zero growth in swap-used and swapouts across monitored handoff and
[postflight](../target/bumblebee-clear-qk-radix-live.IXOHEo6y/postflight.json).
The report was published after handoff; the owned checkout, staging
and audit process were gone at
[cleanup](../target/bumblebee-clear-qk-radix-live.IXOHEo6y/cleanup.log).
The slot was released. This is pinned CPU evidence only.

**Generated protected continuation: floor25 and a four-product bridge.**
Use fixed floor25 for the first protected packet: it passed the
generated dense and pinned CPU screens and provides about four times
the pinned score-box headroom. Keep floor24 as CPU evidence.

The existing owned K driver takes one fixed-INT8 matrix and one digit
per row; the Q adapter consumes one masked four-block cohort with one
operation. `NativeKeyCache.append` handles up to two activation limbs,
and `WideQueryPlan` admits only unshifted INT8 with one Q lift cohort.
None can consume the four-product radix protocol by changing a
precision flag. Freeze the role-local bridge first at
`0a5afd5e422585b083490e41a42765f207555f9b`: `RadixProductOrder`
domain-separates `(0,0),(0,1),(1,0),(1,1)` from the projection operation
and `LocalRadixDot` consumes only the bound role/session/shape/unit in
that order, combining the centered local words with `1,255,255,65025`.
Swap, replay, wrong-role or cancellation discards partial state.
The lightweight suite passed 173 tests, seven opt-in native skips.
The bridge has not yet been wired to BFV delivery or the cache.

**Next generated native packet definition (no runnable command yet).**

1. Adapt existing owned K packing and Q blocks
   `256+256+256+128` to deliver one generated cohort at a time. Bind
   projection/session/request, row and phase, activation and weight
   digit, and block/lane order before issuing one-use endpoints.
   Commit the weight pair to the admitted full-word matrix and validate
   block frames before delivery. For each limb use separate provider
   masks and the existing identity centered lift; multiply by radix
   powers only in ring64, before client bias and public f16 RoPE.
   Retire BFV ciphertexts and their role buffers before the next cohort.
2. Preflight both limb matrices, raw/recombined dot bounds, signed
   wide-lane bounds and inverse-unit divisibility, plus all 70 shifted
   score boxes before provisioning. Use the explicit bound
   `ceil(B / 2^25)` per signed floored lane, then the existing
   `signed_qk_code_bound` for each grouped score. Use
   `SharedComputeParty.truncate_exact` with one-use mask plus 24 bound
   carries per cohort and a 1,536-element session opening budget.
   Shift completed K rows before the existing bilateral readiness and
   atomic local append; shift Q once before resident grouped multiply
   and sum. Bind both independent units, generation five, floors and
   operation names. V remains a generated retention sentinel.
3. Split the terminal tests: in a separate generated projection-only
   arm, retire both roles/sockets before opening exactly 1,536 wide
   projection codes against independent full-word scalar oracles. In
   the composed success arm, open only 70 scores after retirement;
   compare with independently floored scalar Q/K scores and the original
   FP64 reference. Use fresh sessions and material in every arm. For
   the composed fault, corrupt the final Q limb's final lift label after
   all five shifted KV rows commit. Require 6,144 pairs spent, all five
   row floors spent, unused Q floor and grouped triple canceled, no
   grouped multiply, five unchanged and inaccessible resident K/V
   rows, both roles/sockets retired, no plaintext terminal reconstruction
   and no score/report publication.
4. Count actual framed BFV and peer bytes and separately identify inner
   lift/opening bodies and provisioning traffic (in-process issuance
   is not network delivery). Require positive measured noise on all
   36 actual replies per arm, including the fault. The 16.25 MB BFV
   reuse estimate above is not a gate: a first serial implementation
   can use four independent setups, budgeting about 47.16 MB from
   four times the measured 11,788,721 B framed fixed-INT8 control before
   new tags. Lift quote: 11,249,664 B bodies. Floor25: 1,204,224 B
   opening bodies, 1,536 mask elements and 36,864 carry products; QK:
   143,360 B opening bodies and 4,480 products. Mask/triple ring arrays
   for both roles total 2,672,640 B with all material resident (before
   objects and dealer temporaries). Use serial BFV packing and bounded
   role-local accumulators; price measured-admission-independent
   launch headroom from the prior 4,788,506,568 B generated BFV quote
   plus itemized adapter/material/temp charges with margin before
   freezing a runnable packet. Retain 2 GiB ongoing reserve, 8 GiB
   sampled aggregate cap, normal pressure, zero swap growth and
   deferred no-replace publication through retirement.

**Staged exact-floor consumer bridge (source only).** `admit_radix`
derives both digit matrices and their public BFV bounds from committed
full words. The same rotation planner certifies recombined bounds and
wide lanes. The floor25 binding refuses a nondivisible inverse unit or
lanes outside the strict `2^62` gap. `WideQueryPlan` independently binds
Q and K units and preflights all 70 score bounds over floored lanes.
Its six exact slots are checked against the preprocessing admission
bound to the peer schedule digest. The cache consumes one ordered,
role/session/row/digit-bound residue cohort at a time, rejects malformed
cohorts before taking a lane endpoint, and applies the existing exact
floor before K readiness/append or Q readiness/grouped multiply. A
late Q refusal clears its accumulator, cancels remaining preprocessing
and closes the peer without replacing earlier KV. The generated
success/fault tests stub BFV and lift, exercise real exact-floor
dealer/peer/compute/KV paths, and compare only retired terminal scores.

**Ordered BFV transport extension (source only).** The owned K adapter
now admits one full-word matrix and derives the two immutable weight
planes from the committed bytes. It uses one setup, executes
`(0,0),(0,1),(1,0),(1,1)` within each of the five rows, and releases
role-local residues only after the client accepts the bound reply and
checks positive noise. The last product additionally requires half-close
in both directions. The existing Q adapter stages four complete
four-block cohorts, each tagged with a distinct product-and-join
commitment; it validates the whole cohort, checks all four noise
budgets, and checks end-of-cohort before releasing client residues.
Both use existing owned packing and separate consuming sinks. The
one-limb framing and delivery are unchanged. This extension refuses
all-zero digit rows before evaluation: the current owned packing
evaluator has no zero-plaintext product path.

The implemented transport uses 24 encrypted queries (20 K, 4 Q), 36
masked replies (20 K, 16 Q), and 24 acknowledgments. Its fixed framing
quote is about **32.69 MB per arm**: roughly 10.69 MB K (one setup,
459,264 B committed weights), and 22.00 MB Q (four setups, one per
product). K counts fixed frame bytes in the driver and checks them
against its quote; Q computes its fixed framing quote, including
Connection lengths. This conservative transport re-encrypts per
product and uses the existing fresh Q setup; the 16.25 MB estimate
above assumes setup and ciphertext reuse that this path does not use.
Protected work is separately quoted above: 6,144 one-use lifts,
1,536 exact-floor masks, 36,864 carry products, and 4,480 grouped
multiply products on success; it excludes provisioning and peer
envelopes. Dense positive noise on all 36 replies remains a live gate.

Static test definitions exercise legacy framing, plane and schedule
binding, missing/swapped/replayed Q blocks, and late trailing K/Q
traffic or staged Q refusal. The supervised native test below binds the
adapters to the exact-floor owners. Its cases have only lightweight
evidence so far.

**Lightweight validation after FuseFSS released the slot.** The first
passes exposed and corrected an indentation error in the K provider
loop, an old private helper reference after moving the BFV certificate
helper, and fixtures that indexed the already flat activation planes.
The following selection passed **186 tests** (7 native opt-ins
skipped, 23 HE cases deselected). It includes both stubbed floor25
arms, ordered K/Q delivery and refusal controls, and the prior
one-limb parity, transport and retirement controls. No real BFV,
native lift, or checkpoint was exercised.

```sh
env PLLM_TEST_BUMBLEBEE_NATIVE_LIFT=0 PLLM_TEST_BUMBLEBEE_NATIVE_Q=0 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1 .venv/bin/python -m pytest -q --tb=short -m 'not he' \
  tests/test_qwen_bumblebee_trained_key.py tests/test_qwen_bumblebee_query_rope.py \
  tests/test_qwen_bumblebee_share_handoff.py
```

**Frozen generated native floor25 packet for independent review.**
Projection source: `8661b887e38dd6621cb79895cf06402d04625529`.
Corrected score/fault source: `019b1222f38a1cf5a3144df3caf1dca4ffd20b83`.
The same lightweight selection passed **191 tests** (7 native opt-ins skipped, 26 HE cases
deselected); all three new native cases collected without running. The
generated dense fixture covers four prefill K rows, one decode K row,
and one full-width decode Q. Each BFV product, the recombined lane
bounds and all 70 score bounds are checked before dealer provision.
Q and K retain their independently bound units; V is a resident sentinel.

| Case | Gate |
|---|---|
| `projection` (separately authorized) | After both roles and sockets retire, compare 1,536 signed post-RoPE, post-floor projection codes to the independent scalar oracle. No grouped multiplication or score opening. |
| `score` | After retirement, open only 70 signed scores and check independent integer parity, 1% NRMSE and 5% max error over RMS against FP64. |
| `late-cohort` | Refuse both roles at the last lift lane of the accepted final Q cohort, before exact Q floor. Require all 6,144 lift pairs spent, five K floors of 24 carry exchanges each, unused Q-floor and score material canceled, all five K/V rows preserved byte-for-byte and inaccessible, no terminal openings or result publication. |

Require measured positive noise on all 20 K and 16 Q replies per case.
Expected framing: **10,696,292 B K + 21,992,608 B Q = 32,688,900 B BFV**.
Both transport counters must match the quotes, including Connection
lengths. Require 11,249,664 inner lift bytes (6,144 pairs), excluding peer
envelopes and provisioning. The floor and score costs in the table above
are separate; the fault executes neither the sixth floor nor the score
product. Both roles run in one process. Launch floor: **4,956,278,728 B**
available (prior sequential K/Q quote plus 128 MiB for radix planes and
exact-floor inventory with 25% margin). Require the unchanged 2 GiB
ongoing reserve, 8 GiB sampled aggregate RSS cap, normal pressure, zero
swap growth, and observation through retirement. Successful publication
requires final monitored handoff. The expected protocol refusal is
handled inside a no-report scope. Its aggregate test evidence is emitted
only after owned retirement, a live post-retirement sample, the final
resource decision, monitor join, and confirmed scope release. Final
samples can veto evidence; the reported diagnostics are pre-final
extrema through retirement. Generated regressions cover clean release,
retirement failure, final-observation veto and late monitor-join failure
after the protocol refusal.

For either separately authorized run, use the exact TenSEAL-only
launcher above with `BINDING_ONLY=0` and these substitutions. Keep the
isolated Python 3.13.15, all five hash checks, import and symbol
assertions, offline variables, and thread limits. Use the case-specific
source pin below in the clean HEAD assertion and fresh owned `SCRATCH`
and `JUNIT` per invocation. Require live
exclusivity, disk and host admission before launch. Replace `alarm 120`
with `alarm 600`; add `qk_precision` and `clear_qk` to the launcher
benchmark origin loop. Replace its old opt-in and pytest selector:

```text
Projection authorization
  HEAD=8661b887e38dd6621cb79895cf06402d04625529
  PLLM_TEST_BUMBLEBEE_RADIX_PROJECTION=1 PLLM_TEST_BUMBLEBEE_RADIX_QK=0
  'tests/test_qwen_bumblebee_trained_key.py::test_live_generated_radix_floor25[projection]'

Terminal score/fault authorization
  HEAD=019b1222f38a1cf5a3144df3caf1dca4ffd20b83
  PLLM_TEST_BUMBLEBEE_RADIX_PROJECTION=0 PLLM_TEST_BUMBLEBEE_RADIX_QK=1
  'tests/test_qwen_bumblebee_trained_key.py::test_live_generated_radix_floor25[late-cohort]'
  'tests/test_qwen_bumblebee_trained_key.py::test_live_generated_radix_floor25[score]'
```

**Generated floor25 protected result.** The authorized projection-only
invocation at `8661b887e38dd6621cb79895cf06402d04625529` used packet
`e9098327c0446d1cfe0b8c91399dbdbadd7010e5`; after its teardown, the
fault-then-score invocation at `019b1222f38a1cf5a3144df3caf1dca4ffd20b83`
used packet `d14a3766693d716b82a2b9135e29b3c742108ed4`.
Both used the `fd94428e04f0863dfe87024f5a2f66a522433aed` TenSEAL-only
launcher, isolated Python 3.13.15, and the retained
`a7574dec0f3939bd3141d27f3d340a21c0c11b66` wheel. Both passed
the import-origin checks and all five hash checks. Retained evidence:

- `target/bumblebee-floor25-projection-live.1DG5ciPt/`: `native.xml`,
  `projection-report.json`, and launch, preflight, postflight and cleanup logs.
- `target/bumblebee-floor25-score-live.P8ZAzTyb/`: `native.xml` (including
  the no-report fault evidence), `score-report.json`, and corresponding logs.

| Arm | Result after retirement | K/Q reply noise (bits) | Sampled aggregate peak RSS | Minimum sampled available bytes |
|---|---|---|---:|---:|
| Projection | 1,536/1,536 signed codes; no score product | 22 / 21–22 | 241.45 MiB | 10,597,957,632 |
| Late cohort | Both roles refused; five prior K/V rows byte-identical and inaccessible, no terminal opening or result report | 21–22 / 22–23 | 248.66 MiB | 11,377,721,344 |
| Score | 70/70 signed scores; Q and K stayed unopened; FP64 NRMSE 0.0931554%, max error/reference RMS 0.202374% | 21–22 / 21–22 | 251.92 MiB | 10,645,143,552 |

Each arm measured 20 K and 16 Q positive reply budgets, **10,696,292 B
K + 21,992,608 B Q = 32,688,900 B** framed BFV, and **11,249,664 B**
inner lift traffic for **6,144** spent one-use pairs. Inner-lift traffic
excludes peer envelopes, exact-floor work and provisioning. Projection and
score completed six floors of 24 carry rounds each; only score executed
the grouped multiplication. Fault completed five K floors, spent the
final lift pair before refusing Q, and canceled unused Q-floor and score
material. Scope release and final resource acceptance preceded fault
evidence.

The projection invocation took 51.50 s; fault followed by score took
101.43 s. Entry headroom was 10,762,256,384 B and 11,614,388,224 B
respectively against the 4,956,278,728 B floor; disk had 49 and 48 GiB free.
Both retained the 600 s limits, 2 GiB ongoing reserve, 8 GiB sampled cap,
normal pressure and zero growth in swap-used and swapouts through
handoff. Both checkouts, pytest scratch directories and TenSEAL copies
were removed; no owned process remained and the exclusive slot was
released. RSS covers both roles in one process. This qualifies the
generated floor25 Q/K-to-score slice with resident sentinel V; neither
invocation opened a checkpoint.

**Pinned protected floor25 continuation: source-to-provisioning gap.**
No new arithmetic, checkpoint format or role protocol is needed. The
minimal bridge is a single benchmark-only entry to the existing native
floor25 exercise:

1. Enter the monitored scope before resolving source. Reuse
   `_bounded_checkpoint(include_query=True)` with absolute exact-revision
   cache root, unchanged config/shard publisher pins and mandatory
   Q+K commitment `4da7b571b393b322e759e7be0337fc85c4427fd4b63b1e7241825526de7acdad`.
   Keep the Qwen2.5-0.5B-Instruct revision
   `7ae557604adf67be50417f59c2c2f167def9a775`: authenticated BF16 layer-0
   selection converted by the existing reader to immutable FP32 arrays,
   width 896, 14 Q heads, 2 K heads, dimension 64, unchanged normalized
   prefill 0–3 and decode 4. Verify selected bytes from the same
   authenticated shard descriptor, then close it before admission. Use
   those exact normalized K rows and their final decode row for Q.
2. Bind the verified source identity to a protected floor25 plan digest
   with revision, token schedule, fixed profile/shift, and geometry,
   plus fresh, distinct session and request identities. Quantize K and Q
   once each using `_radix_weights`; encode the two immutable activation
   planes per row with the same public codebook. Use `admit_radix`,
   `_radix_k_schedule`, Q plane validation and `WideQueryPlan` before any
   dealer material or BFV setup. Preserve per-limb signed no-wrap,
   recombined and wide-lane bounds, floor divisibility and strict signed
   gap, distinct Q/K units, and all 70 signed ring64 score certificates
   for that exact join. No dynamic shift, fallback, or reliance on a
   past aggregate CPU report in place of live admission.
3. Run the existing one-use owners, exact floor, and resident join.
   Measure positive noise on all 36 replies and exact BFV/lift counters
   above. Reuse the independent scalar floor/score oracle and original
   FP64 matrix/bias/RoPE reference with the 1%/5% screens. Retire both
   roles and peer sockets before score reconstruction. Open projection
   codes only in a separately authorized diagnostic, if needed. Inject
   final-Q-lane refusal with all five K/V rows preserved and no score or
   result report; gate fault evidence on the corrected no-report
   handoff. Publish only aggregate evidence after the final monitor
   decision. Confirm owned retirement, disk and live limits with a
   source-plus-join launch quote covering source verification,
   simultaneous matrices/digit planes and terminal oracles; the
   generated 4,956,278,728 B admission alone does not qualify that quote.

The concrete missing interface is an immutable, source-bound input to
`_check_radix_floor_join`: it currently unconditionally obtains
`precision._fixture()` and uses a synthetic plan and request.
`diagnose_radix` returns aggregate CPU diagnostics, not admitted
projection bindings; `prepare_pinned_rows` supplies K-only INT8 weight
codes and cannot supply the two-by-two Q/K product schedule. Neither may
be substituted for that input. The smallest testable follow-up is to
extract just the pre-dealer input preparation from the generated
exercise, share its Q activation-plane validation with the delivery
adapter (currently canonicality is checked at delivery), and connect
the pinned reader inside the same monitored entry. A generated control
should prove source/row/plane substitution refuses before material
issuance and retain the projection, score and fault contracts before
freezing an offline pinned command.

**Source-frozen bridge (static only).** The experimental
`test_live_pinned_radix_floor25` entry requires
`PLLM_TEST_BUMBLEBEE_PINNED_RADIX_QK=1` and a separate absolute
`PLLM_BUMBLEBEE_PINNED_RADIX_CACHE`. It exposes only `late-cohort` and
`score`; the prior generated projection diagnostic remains separately
opted in. The controlled stage uses the same exact-revision, same-descriptor
reader and hard-coded independent Q+K pin, then copies the checked FP32
arrays into immutable storage. Both K and Q consume digits derived inside
that stage from the same normalized rows; no caller-supplied planes or
generated fallback enter this path. The plan binds publisher and selection
digests, schedule, dtype, geometry and radix/floor, with separate Q/K
units and fresh session/request identities. Both adapters share the
pre-dealer plane check, and actual admission rechecks all limb, rotation
and ring bounds. BFV's nonzero-weight-row requirement for each plane is
also checked at that point; the CPU evidence alone does not establish it.

The source-plus-join launch estimate is **5,040,228,808 B**: the previous
4,956,278,728 B join floor already includes checkpoint backing; add
67,160,064 B for reader and immutable FP32 snapshots, overlapping matrix
work and FP64 oracle scratch, and hash scratch, plus 16,790,016 B margin.
The policy retains the 2 GiB ongoing reserve and 8 GiB sampled cap with
normal pressure and zero swap growth. Existing owner retirement, late
cohort cancellation and no-report handoff gates are reused. Source-only
regressions define digest and geometry substitution, invalid K/Q planes,
BFV and ring bound refusal, resource veto before source or material issue,
and generated success/fault with different Q/K units. These definitions
now pass in the same lightweight three-file selection documented above:
**205 passed, 7 skipped, 28 deselected**, with
`PLLM_TEST_BUMBLEBEE_PINNED_RADIX_QK=0`. The ring refusal uses dense
generated Q/K weights with both radix digits saturated: BFV limb and
wide-lane certificates admit, the real signed ring64 score certificate
rejects, and the dealer tripwire stays uncalled. Separate coverage checks
both generated Q activation planes are nonzero. The rollback check
compares every prior local K/V tensor after late refusal. Collection-only
with the radix opt-ins enabled found six cases across
`test_live_generated_radix_floor25`, `test_live_pinned_radix_floor25`, and
`test_live_pinned_trained_wide_packet`; none executed. Pinned launcher
review and fresh authorization remain required; protected trained parity
and separate-process custody remain unqualified.

**Frozen pinned protected floor25 command for independent launcher review.**
Executable source is `48f043775a0ade2712c00142aabae1f1dae276f8` (independent
source review: 18 focused passes). Execute only after separate authorization
for one fault-then-score invocation. Both cases independently verify the
same source and use fresh session, request and one-use material. `-x`
stops before score if the fault or its monitored retirement is not accepted.
No projection opening is in this invocation; any diagnostic opening needs
its own reviewed selector and authorization.

- Source is the already verified offline root `/Users/blairhudson/.cache/huggingface/hub`.
  Read only `models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775/`
  members `config.json` and `model.safetensors`, using the existing
  bounded exact-cache reader. The publisher pins are config
  `18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45`
  and shard `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`.
  Mandatory Q+K commitment:
  `4da7b571b393b322e759e7be0337fc85c4427fd4b63b1e7241825526de7acdad`.
  Hash the 988,097,824 B shard and read its bounded selection on the
  same descriptor; verify identity and close before provisioning. No
  cache lookup or content access in launcher binding mode, and no
  cache metadata, alternate revision, fallback, or network in either arm.
- Layer 0, BF16 selected token-embedding rows, RMSNorm weight, and Q/K
  weights and biases staged as immutable FP32. Tokens `9707, 11, 1495, 0, 198`
  at prefill positions 0–3 and decode position 4 supply five normalized
  K inputs and the final Q input. Width 896; 14 Q and 2 K heads of 64,
  each K head serving seven Q heads. V is a resident sentinel.
- Four ordered radix-255 products use public activation codebook and
  separate Q/K weight and rotation units. Each uses signed BFV no-wrap
  at modulus 1,073,692,673; check recombination, strict signed wide-lane
  gap, floor divisibility, nonzero weight-plane rows, and all 70 exact
  floor25 signed ring64 score bounds before material issuance. The
  post-floor score unit is the product of independent Q and K floor
  units. Score success means **70/70** signed terminal words versus the
  independent full-word scalar integer oracle, plus **≤1% NRMSE and ≤5%
  maximum absolute error/reference RMS** versus the independent
  unquantized FP64 projection, bias and RoPE reference. Keep Q/K unopened
  and reconstruct only after both roles and sockets retire.
- Both arms must measure positive reply noise on **20 K + 16 Q**
  replies and exact framed BFV **10,696,292 B K + 21,992,608 B Q =
  32,688,900 B** and **11,249,664 B** inner lift traffic for **6,144**
  spent pairs. Noise is measured; prior generated 21–23 bits is not
  a pinned noise result. Lift traffic excludes peer envelopes, floor
  work and provisioning. Success completes six floors of 24 carry
  exchanges each and the grouped score product. Fault refuses both
  roles on the final Q lift lane after five K floors, spends the last
  lift pair, cancels unused Q-floor and score material, preserves all
  five K/V rows byte-for-byte and inaccessible, and emits neither
  scores nor a result report. Fault evidence requires final resource
  acceptance and scope release. Success publishes aggregate evidence
  only, with deferred no-replace publication after monitored retirement.

From a detached checkout of the exact source, set `RUN` to an existing
fresh absolute owned directory under the main workspace `target/`.
For native execution independently confirm exclusive custody, no
competing native/build/benchmark workload, and at least 1 GiB free
on the scratch volume. Capture the preflight baseline and verify
**5,040,228,808 B** launch headroom using the Darwin free+inactive
identity before source resolution. The test scope enforces **2 GiB**
ongoing reserve, **8 GiB** sampled aggregate RSS at 50 ms, normal
pressure and zero growth in both swap used and swapouts through
retirement and report handoff. Both roles run in one process; no
per-role RSS or SEAL-pool measurement. Keep the 600 s invocation
timeout and existing inner deadlines. Capture launcher stdout/stderr
under `RUN`. `BINDING_ONLY=1` is the default, requiring no binary
imports, pytest, or checkpoint access; only set `BINDING_ONLY=0`
after authorization and independent launch preflight.

```sh
(
  set -eu
  ROOT=/Users/blairhudson/workspace/pllm
  PYTHON="$ROOT/target/bumblebee-wide-qk.7rZAKeHn/venv/bin/python"
  CACHE=/Users/blairhudson/.cache/huggingface/hub
  : "${RUN:?set a fresh absolute owned run directory under target}"
  case "$RUN" in "$ROOT"/target/*) ;; *) exit 1 ;; esac
  SCRATCH="$RUN/pytest"
  JUNIT="$RUN/native.xml"
  test -d "$RUN"
  test ! -e "$SCRATCH"
  test ! -L "$SCRATCH"
  test ! -e "$JUNIT"
  test ! -L "$JUNIT"
  test "$(git rev-parse HEAD)" = 48f043775a0ade2712c00142aabae1f1dae276f8
  test -z "$(git status --porcelain --untracked-files=all)"
  test "$(df -Pk "$RUN" | awk 'NR == 2 {print $4}')" -ge 1048576
  unset PYTHONHOME PYTHONPATH PYTEST_ADDOPTS PYTEST_PLUGINS HF_HUB_CACHE
  SITE=$("$PYTHON" -E -s -c 'import sysconfig; print(sysconfig.get_path("platlib"))')
  WORKSPACE_SITE="$ROOT/.venv/lib/python3.13/site-packages"
  TEN_CACHE="$(uv cache dir)/wheels-v7/pypi/tenseal/0.3.17-cp313-cp313-macosx_14_0_arm64"
  TEN_ONLY=$(mktemp -d "$RUN/tenseal-only.XXXXXXXX")
  trap 'rm -r "$TEN_ONLY"' EXIT
  cp -R "$TEN_CACHE/tenseal" "$TEN_ONLY/"
  cp "$TEN_CACHE/_sealapi_cpp.cpython-313-darwin.so" \
    "$TEN_CACHE/_tenseal_cpp.cpython-313-darwin.so" "$TEN_CACHE/libtenseal.dylib" "$TEN_ONLY/"
  test -z "$(find "$TEN_ONLY" -type l -print)"
  /usr/bin/time -l env PLLM_TEST_BUMBLEBEE_PINNED_RADIX_QK=1 \
    PLLM_BUMBLEBEE_PINNED_RADIX_CACHE="$CACHE" \
    PLLM_TEST_BUMBLEBEE_RADIX_PROJECTION=0 PLLM_TEST_BUMBLEBEE_RADIX_QK=0 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
    SITE="$SITE" WORKSPACE_SITE="$WORKSPACE_SITE" TEN_ONLY="$TEN_ONLY" BINDING_ONLY="${BINDING_ONLY:-1}" \
    /usr/bin/perl -e 'alarm 600; exec @ARGV or die "exec: $!"' \
    "$PYTHON" -E -s -c '
import hashlib, importlib, json, os, runpy, sys
from importlib.machinery import PathFinder
from pathlib import Path

site, workspace, ten = (Path(os.environ[n]).resolve() for n in ("SITE", "WORKSPACE_SITE", "TEN_ONLY"))
source = Path.cwd()
assert sys.prefix != sys.base_prefix and sys.version_info[:3] == (3, 13, 15)
assert site.is_relative_to(Path(sys.prefix).resolve())
assert not any(Path(p).resolve().is_relative_to(workspace) for p in sys.path)
assert [p for p in sys.path if PathFinder.find_spec("pllm", [p])] == [str(site)]
assert not PathFinder.find_spec("tenseal")
sys.path.append(str(ten))

def origin(name, root, search=None):
    spec = PathFinder.find_spec(name, search)
    assert spec is not None and spec.origin is not None, name
    path = Path(spec.origin).resolve()
    assert path.is_relative_to(root), (name, path)
    print(name, path, flush=True)
    return path

def package(name, root, search=None):
    lookup = name if search is None else name.rsplit(".", 1)[-1]
    spec = PathFinder.find_spec(lookup, search)
    assert spec is not None and spec.submodule_search_locations, name
    paths = [Path(path).resolve() for path in spec.submodule_search_locations]
    assert all(path.is_relative_to(root) for path in paths), (name, paths)
    if spec.origin is not None:
        origin(name, root, search)
    else:
        print(name, paths, flush=True)
    return list(map(str, paths))

def pin(path, expected):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    assert actual == expected, (path, actual)
    print(actual, path, flush=True)

pllm = package("pllm", site)
runtime = package("pllm.runtime", site, pllm)
pin(origin("pllm._native", site, pllm), "0c363a43b7cca0a7b71477ba0544617d04cf13f0ef24fa4109a4a2e81720b31e")
pin(origin("pllm.runtime.shared_attention_bounds", site, runtime), "106070b4ede326ca39de02b2a61c37e43b4714ab0328b805b1dc01c445394dc9")
for name in ("coefficient_repacking", "source_io", "host_swap", "benchmark_resources"):
    origin(f"pllm.runtime.{name}", site, runtime)
for name in ("numpy", "pytest"):
    origin(name, site)
tenseal = package("tenseal", ten)
origin("tenseal.sealapi", ten, tenseal)
pin(origin("_sealapi_cpp", ten), "218c23e6ce1291f5ef91f5db35be19fe6dbe901132366732acdb8895bde51b14")
pin(origin("_tenseal_cpp", ten), "56aa375311ac47ee34c47296f8ccb372b79f42180827f1faee5166d8a4de81f7")
pin(ten / "libtenseal.dylib", "307ceeb8c0f88e9f67fb29526eb14bb05f86721fb83a7c206463b0a19e28b313")
examples = package("examples", source)
benchmarks = package("examples.benchmarks", source, examples)
for name in ("trained_key", "wide_rope", "share_handoff", "coefficient_pair",
             "qk_precision", "clear_qk", "clear_diagnostic", "linear"):
    origin(f"examples.benchmarks.qwen_bumblebee_{name}", source, benchmarks)
for name in ("trained_key", "query_rope"):
    origin(f"test_qwen_bumblebee_{name}", source, [str(source / "tests")])

binding_only = os.environ["BINDING_ONLY"]
assert binding_only in {"0", "1"}
if binding_only == "1":
    assert not {"pllm", "pllm._native", "tenseal", "_sealapi_cpp", "_tenseal_cpp"} & sys.modules.keys()
    print("Binding-only preflight passed; no PLLM or TenSEAL imports.")
else:
    for name, root in (
        ("pllm", site), ("pllm._native", site),
        ("pllm.runtime.shared_attention_bounds", site), ("pllm.runtime.coefficient_repacking", site),
        ("pllm.runtime.source_io", site), ("pllm.runtime.host_swap", site),
        ("tenseal", ten), ("tenseal.sealapi", ten), ("_sealapi_cpp", ten), ("_tenseal_cpp", ten),
    ):
        module = importlib.import_module(name)
        assert Path(module.__file__).resolve().is_relative_to(root), (name, module.__file__)
    assert sys.modules["tenseal"].__version__ == "0.3.17"
    assert callable(sys.modules["pllm.runtime.shared_attention_bounds"].signed_qk_code_bound)
    assert callable(sys.modules["pllm.runtime.coefficient_repacking"].pack_lwes_owned)
    for symbol in ("generated_centered_lift_issue", "coefficient_repacking_extract",
                   "coefficient_repacking_embed", "coefficient_repacking_divide"):
        assert callable(getattr(sys.modules["pllm._native"], symbol))
    baseline = sys.modules["pllm.runtime.host_swap"].host_snapshot()
    print("Pre-source host baseline:", json.dumps(baseline, sort_keys=True), flush=True)
    assert baseline["available_estimate_source"] == "pllm.darwin.HOST_VM_INFO64.rev1.free_count+inactive_count.v1"
    assert baseline["pressure"] == "normal" and baseline["available_estimate_bytes"] >= 5_040_228_808
    runpy.run_module("pytest", run_name="__main__", alter_sys=True)
' -q -x --tb=short -o pythonpath= -o junit_family=xunit1 --basetemp "$SCRATCH" \
    --junitxml "$JUNIT" \
    'tests/test_qwen_bumblebee_trained_key.py::test_live_pinned_radix_floor25[late-cohort]' \
    'tests/test_qwen_bumblebee_trained_key.py::test_live_pinned_radix_floor25[score]'
)
```

Launcher validation: `/bin/sh -n` and the exact default binding-only
command passed from a clean detached `48f04377`. All five hashes and
expected origins matched; no binary imports, pytest scratch, JUnit
file, or checkpoint resolution occurred. The detached checkout and
owned TenSEAL staging were removed. Both exact selectors had already
collected on this source; runtime launch remains untested.

After exit, verify both exact selectors passed and retained distinct
aggregate JUnit properties, with the score report present only in its
case's scratch directory and no fault report/staging. Preserve the
aggregate score report and JUnit, launcher and cleanup logs in `RUN`.
Check postflight and post-cleanup pressure and swap against preflight
and confirm no owned process, checkout, pytest scratch, or TenSEAL
staging remains before releasing custody. Report counters and resource
scope or the exact refusal; no fallback or unchanged retry. The first
authorized success would cover only the pinned layer-0 protected
Q/K-to-score slice, with both roles in one process.

**Pinned protected floor25 QK result.** One authorized invocation from
clean `48f043775a0ade2712c00142aabae1f1dae276f8` used the independently
reviewed `ee0a915a2c92089e9d385a080272a8d56a1f560d` launcher. All five
launcher hashes and import origins passed. Both cases verified the
publisher-pinned revision `7ae557604adf67be50417f59c2c2f167def9a775`
and Q+K commitment `4da7b571b393b322e759e7be0337fc85c4427fd4b63b1e7241825526de7acdad`
using the same-descriptor reader, with plan digest
`2e5ab5d54d638dc873c9dd06531f6cbde959a2da14c396df557d40e131542ba6`.
The late-cohort case spent all **6,144** pairs, canceled unused Q-floor
and score material, preserved five prior K/V rows byte-for-byte and
inaccessible, and produced neither terminal openings nor a report.
Fault evidence passed final resource acceptance, monitor join and scope
release. In the score case both owners and peer sockets retired before
terminal reconstruction; **70/70** signed scores matched the independent
integer oracle without opening Q or K. Against independent FP64, NRMSE
was **0.01656341%** and maximum absolute error/reference RMS was
**0.05888705%**. The scope passed monitored aggregate-report handoff.

| Observation | Late cohort | Score |
|---|---:|---:|
| Positive reply noise (20 K + 16 Q) | 21–22 bits | 21–23 bits |
| Framed BFV (10,696,292 B K + 21,992,608 B Q) | 32,688,900 B | 32,688,900 B |
| Inner lift (excludes peer envelopes and provisioning) | 11,249,664 B | 11,249,664 B |
| Sampled aggregate peak RSS, one process with both roles | 258,703,360 B | 264,699,904 B |
| Minimum sampled available memory | 11,434,082,304 B | 11,617,550,336 B |

Packet wall time was **100.93 s**. At launch, available memory was
11,753,652,224 B against 5,040,228,808 B required, with 50,854,420 KiB
free on the scratch volume at the initial disk check. The 2 GiB ongoing
reserve and 8 GiB sampled cap held. Pressure stayed normal, with no
increase in swap used (2,294,087,680 B) or swapout count (92,303,281 pages)
through monitored handoff and post-cleanup. Checkout, scratch and owned
TenSEAL staging were removed, no owned process remained, and the slot
was released.

Authoritative evidence: [native.xml](../target/bumblebee-pinned-floor25-live.6iGP1RhG/native.xml)
(`a0373c464173ec33548f2ab9b1669b3111c02b598c3f8445754c5dbe6f658e9b`).
The outer archival glob missed the standalone score JSON before scratch
cleanup. [score-report-from-junit.json](../target/bumblebee-pinned-floor25-live.6iGP1RhG/score-report-from-junit.json)
(`78ceec348f51a64b59487dcd4fe913e4d2da5b5fe03d4cbcfaee2ea9ae309fa5`)
is the score test's JUnit property, populated by reading the published
aggregate JSON; it is not the original report file. No rerun occurred.
See also [launcher log](../target/bumblebee-pinned-floor25-live.6iGP1RhG/launcher.log),
[cleanup log](../target/bumblebee-pinned-floor25-live.6iGP1RhG/cleanup.log)
and [post-cleanup host sample](../target/bumblebee-pinned-floor25-live.6iGP1RhG/postcleanup.json).
Qualification covers only pinned layer-0 in-process protected QK with
resident sentinel V, through the raw grouped score boundary.

**Next protected attention slice: real resident V, then a shared score consumer.**

1. **Extend the existing projection and KV handoff.** The Q+K reader
   does not stage V. Extend its bounded range inventory to layer-0
   `self_attn.v_proj.{weight,bias}` (BF16 `[128,896]` and `[128]`;
   229,632 selected bytes). Keep the same publisher checks, config/shard
   metadata and descriptor lifetime, and independently attest a distinct
   Q+K+V commitment. V uses the same normalized 4+1 inputs and positions
   as K, does not use RoPE, and needs its own projection/plane identity
   and client-only bias addition. Reuse ordered four-product BFV delivery,
   centered lift, `LocalRadixDot` and exact truncation; factor out the
   common post-dot affine/scale step, with identity instead of rotation
   for V. Require signed BFV no-wrap for every product, signed
   recombination and bias bounds, and a strict exact-truncation gap
    before issuance. The existing cache callers require equal K/V scale.
    The generated radix K/V handoff opts into independent units while
    preserving stable shape and scale
   independently per member, with group geometry and shared generation
   unchanged; do not relabel V as K scale. Bind both completed row owners
   to the same session, request, row and generation before readiness
   and atomic local append. A late V refusal burns remaining inventory
   and retires both roles without replacing either member of prior KV.
   This readiness exchange does not establish distributed atomic commit.
2. **Consume raw scores as shares before retirement.**
   `_score_resident` already returns one `SharedTensor` per role, shaped
   `[1,14,1,5]`, at denominator `S_q*S_k` for independent floor25
   denominators `S_q` and `S_k`. Bind the downstream consumer to the
   same KV generation and GQA mapping. Apply Qwen's exact head-dimension
   factor `1/8` and a certified signed-floor conversion into the
   consumer's fixed-point denominator `S`: desired code is
   `floor(raw_score*S/(8*S_q*S_k))`. Combining shifts can avoid a
   wider intermediate because the ratios are dyadic; validate
   shift/width, signed bounds and scale metadata rather than dividing
   each role's share or reinterpret-casting to a different real value.
   `NetworkSharedAttention.run` currently recomputes QK and requires a
   common Q/K/V scale. Extract its post-logit polynomial normalization
   and tiled weighted-value contraction into shared consuming stages.
   Its polynomial requires certified `abs(logit) <= 1/2`; ring64
   certification of raw QK alone does not establish that range.
   Preflight denominator, reciprocal, exact shifts and weighted signed
   accumulators; for probability-word bound `B_p` and V-word bound
   `B_v`, a five-token contraction needs `5*B_p*B_v` checked before
   truncation. Preserve independent V denominator after the final
   probability-scale floor. Use explicit peer-bound exact session
   admission and one-use material, not the reference's default
   probabilistic truncation. Score, probabilities, and V stay unopened;
   only terminal context is compared after teardown in the generated
   control.
3. **SIGMA reuse choice.** The existing typed masked-wire
   `CausalSoftmaxSpec` has signed Q12 in a 50-bit common-additive-masked
   edge, signed38 source-code limits, and at most three original row
   positions. Its weighted-values test already keeps probabilities and
   V closed through downstream projection, but that path cannot
   accept the five-token ring64 additive shares here. General use needs
   a reviewed consuming share-to-common-mask conversion with native
   edge/range owners and transitive dealer/evaluator separation, plus
   wider-row softmax admission. Splitting a row into independent softmax
   calls changes its max and denominator. Reuse shared additive
   value contraction first; use SIGMA's integer/source oracles as
   comparison inputs, without treating the polynomial as SIGMA or
   widening either contract by configuration.

**First generated packet proposal.** Use the same 4+1/GQA geometry,
nonzero signed V at a deliberately different unit from K, and independent
Q/K units. Use the same four ordered projection cohorts with generated
BF16 inventory/substitution checks and a scalar V oracle; the composed
test sees only terminal context. First regress swapped/stale V cohorts
and refusal on the final V lane: certify all stages before issuance,
preserve both caches, burn or cancel unused material, and withhold
publication through monitor join. Then use a generated fixture with a
certified polynomial-domain score bound to check exact integer context
and independent FP64 attention error; include out-of-domain and
wrong-unit early refusals. Exercise public causal exclusion on a prefill
row separately, since every cached token is visible at decode position
4. Keep a real monitored scope and pin ordinary launch inputs before
any future native attempt.

With a separate V setup, the original K-sized four-product estimate was
**20 additional replies, 10,696,292 B BFV, 2,560 lift pairs and
4,687,360 B inner lift**; total composed quote becomes 56 replies,
43,385,192 B BFV, and 8,704 pairs/15,937,024 B inner lift before floors,
softmax and peer envelopes. A five-token decode alone adds 4,480
lane products in value contraction. These are geometry quotes; future
noise and exact-floor/softmax wire measurements, three-projection live
allocation/admission (including peer frames and one-use material),
and pinned softmax accuracy remain open. The later paired K/V transport
reuses a setup and has a lower composed wire quote below.
The 5,040,228,808 B launch quote applies only to the completed QK packet.
No checkpoint, provider, native, or build work was needed for this audit.

**Generated floor25 V handoff (lightweight).** The owned coefficient
driver can now interleave K-low/low through K-high/high, then all four
V products, at each existing 4+1 position. It reuses one BFV setup and
sends a second, separately validated weight frame. The pre-dealer
schedule verifies both plane sets, their signed BFV product bounds,
matching activation planes, and the K/V geometry. Full-word dot
recombination, client-only bias, and signed wide/floor bounds are
checked before material issue. V uses a separately bound inverse unit
and identity in place of RoPE. Each role stages its completed K floor
until the corresponding V floor and bilateral readiness complete;
only then does it install both rows at the next resident generation.
K-only transport admission and the wide QK join require RoPE for K
and Q. The paired K/V transport admits identity V only in its V
position. A generated regression passes a full valid V schedule,
with independently bound value weights and units, to both K
boundaries and verifies refusal before the dealer can run.

The generated projection-only diagnostic compares 640 signed V codes
against an independent full-word integer oracle after both owners and
sockets retire. FP64 NRMSE is **0.05843%** and maximum error/reference RMS
is **0.20822%** (unchanged 1%/5% screens). A final V lift refusal spends
all 5,120 K/V lift pairs and cancels the unused V floor; a swapped final
cohort spends 4,992 pairs and cancels 128. Both faults keep the first
four K/V rows byte-for-byte, discard the staged fifth K and partial V,
retire both roles, empty their inventories, and publish nothing.
Generated controls also reject substituted activation planes and a
signed-wide overflow before provisioning. Masked BFV residues and
centered lift are stubbed; peer exact floors, KV installation and
publication/retirement gates run through the ordinary shared APIs.
The focused suite passed **196 tests**, with 3 opt-ins skipped and 28 HE
cases deselected:

```sh
env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m pytest -q -m 'not he' \
  tests/test_qwen_bumblebee_trained_key.py tests/test_qwen_bumblebee_query_rope.py \
  tests/test_shared_attention_bounds.py
```

| Geometry estimate | Added V | Q/K/V total, before softmax |
|---|---:|---:|
| BFV replies | 20 | 56 |
| Framed BFV bytes, sharing K setup | 5,874,780 | 38,563,680 |
| One-use centered lift pairs | 2,560 | 8,704 |
| Inner lift bytes | 4,687,360 | 15,937,024 |
| Floor25 mask elements / carry products | 640 / 15,360 | 2,176 / 52,224 |
| Floor25 bidirectional opening bodies | 501,760 B | 1,705,984 B |

The K/V-only transport quotes 40 BFV replies and 16,571,072 framed
bytes. Quotes exclude peer envelopes, provisioning and score/softmax
traffic. Added V floor material uses 1,024,000 B of resident two-role
mask/triple ring arrays before object and dealer scratch. For a future
serialized K/V-then-Q run, budget a conservative **5,070,375,368 B**
launch with 2 GiB reserve: take the existing 5,040,228,808 B pinned QK
quote, add eight 8-byte equivalents for V matrix work (7,340,032 B)
and 16 MiB for V floor records, staging, frame and terminal scratch,
then add 25% to the increment. Keep the 2 GiB ongoing reserve, 8 GiB
sampled cap, normal pressure and zero swap growth through retirement
and handoff. This is an estimate; native reply noise and allocation
are unmeasured for this seam.

**Pending measured V packet.** Require 40 individually measured positive
BFV reply noise budgets, exactly 16,571,072 framed BFV bytes and 5,120
one-use lift pairs per complete K/V transcript. The success arm must
complete ten signed floors and reproduce all 640 signed V codes and
the FP64 screens after both roles and transports retire. The last-lane
refusal must spend all 5,120 pairs; the swapped final cohort must spend
4,992 and cancel 128. Both fault arms must complete nine floors, cancel
the unused final V floor, preserve both four-row resident prefixes,
and withhold projection and report output through final observation,
monitor join and scope release. The positive-noise and fixed wire
counts apply to a fault injected at the consuming boundary after BFV
delivery; a transport-level rejection must account for actual traffic
without claiming a complete transcript.

#### Generated native K/V launcher (review pending)

Run projection separately from the two refusal cases. The actual K/V-only
launch floor is **3,086,785,888 B**: 751,441,792 B subtotal for one
client/provider setup and one live BFV cohort, two radix matrices, live
lift endpoints, peer buffers, floors and terminal scratch (including the
fixture's unused Q allocation), plus 25% margin and 2 GiB host reserve.
No checkpoint reader, Q projection or grouped score runs. Live limits are
2 GiB ongoing headroom using Darwin free+inactive, 8 GiB sampled aggregate
RSS at 50 ms, normal pressure, zero swap-used and swapout growth, and
600 s per invocation with the existing inner deadlines. RSS includes both
roles in one process and any owned children; no per-role or SEAL-pool RSS.

The retained wheel predates `SharedKVCache.append(independent_units=...)`.
The launcher binds only that Python module to the hash-verified frozen
checkout, without putting the source package on `sys.path` or modifying the
wheel. The other PLLM runtime modules and native extension come from the
verified installed wheel, and TenSEAL comes from the isolated copy.
Review this mixed source/wheel binding before any native authorization.

From a clean detached checkout at `1fea5fff`, set `RUN` to a fresh
owned absolute directory under the main workspace `target/`; use a different
directory for each arm. Before `BINDING_ONLY=0`, confirm exclusive custody,
free disk, launch headroom, normal pressure and baseline swap. Retain launcher
stdout/stderr. Default `BINDING_ONLY=1` verifies origins and hashes without
PLLM/TenSEAL imports or pytest. `ARM=projection` opens only V after retirement;
`ARM=faults` opens nothing.

```sh
(
  set -eu
  ROOT=/Users/blairhudson/workspace/pllm
  PYTHON="$ROOT/target/bumblebee-wide-qk.7rZAKeHn/venv/bin/python"
  : "${RUN:?set a fresh absolute owned run directory under target}"
  case "$RUN" in "$ROOT"/target/*) ;; *) exit 1 ;; esac
  SELECTOR=tests/test_qwen_bumblebee_trained_key.py::test_live_generated_radix_kv
  case "${ARM:-projection}" in
    projection) set -- "$SELECTOR[projection]" ;;
    faults) set -- "$SELECTOR[late-v]" "$SELECTOR[swapped-v]" ;;
    *) exit 1 ;;
  esac
  SCRATCH="$RUN/pytest"
  JUNIT="$RUN/native.xml"
  test -d "$RUN"
  test "$(cd "$RUN" && pwd -P)" = "$RUN"
  test ! -e "$SCRATCH" && test ! -L "$SCRATCH" || exit 1
  test ! -e "$JUNIT" && test ! -L "$JUNIT" || exit 1
  test "$(git rev-parse HEAD)" = 1fea5fffee179b777ef581d7adcf55c7ceae6e6a
  test -z "$(git status --porcelain --untracked-files=all)"
  test "$(df -Pk "$RUN" | awk 'NR == 2 {print $4}')" -ge 1048576
  unset PYTHONHOME PYTHONPATH PYTEST_ADDOPTS PYTEST_PLUGINS HF_HUB_CACHE
  SITE=$("$PYTHON" -E -s -c 'import sysconfig; print(sysconfig.get_path("platlib"))')
  WORKSPACE_SITE="$ROOT/.venv/lib/python3.13/site-packages"
  TEN_CACHE="$(uv cache dir)/wheels-v7/pypi/tenseal/0.3.17-cp313-cp313-macosx_14_0_arm64"
  STAGING=$(mktemp -d "$RUN/bindings.XXXXXXXX")
  trap 'rm -r "$STAGING"' EXIT
  TEN_ONLY="$STAGING/tenseal-only"
  mkdir "$TEN_ONLY" "$STAGING/tmp"
  cp -R "$TEN_CACHE/tenseal" "$TEN_ONLY/"
  cp "$TEN_CACHE/_sealapi_cpp.cpython-313-darwin.so" \
    "$TEN_CACHE/_tenseal_cpp.cpython-313-darwin.so" "$TEN_CACHE/libtenseal.dylib" "$TEN_ONLY/"
  test -z "$(find "$TEN_ONLY" -type l -print)"
  /usr/bin/time -l env PLLM_TEST_BUMBLEBEE_RADIX_KV=1 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
    TMPDIR="$STAGING/tmp" SITE="$SITE" WORKSPACE_SITE="$WORKSPACE_SITE" \
    TEN_ONLY="$TEN_ONLY" BINDING_ONLY="${BINDING_ONLY:-1}" \
    /usr/bin/perl -e 'alarm 600; exec @ARGV or die "exec: $!"' \
    "$PYTHON" -B -E -s -c '
import hashlib, importlib, json, os, runpy, sys
from importlib.machinery import PathFinder
from pathlib import Path

site, workspace, ten = (Path(os.environ[n]).resolve() for n in ("SITE", "WORKSPACE_SITE", "TEN_ONLY"))
source = Path.cwd()
assert sys.prefix != sys.base_prefix and sys.version_info[:3] == (3, 13, 15)
assert site.is_relative_to(Path(sys.prefix).resolve())
assert not any(Path(p).resolve().is_relative_to(workspace) for p in sys.path)
assert [p for p in sys.path if PathFinder.find_spec("pllm", [p])] == [str(site)]
assert not PathFinder.find_spec("tenseal")
sys.path.append(str(ten))

def origin(name, root, search=None):
    lookup = name if search is None else name.rsplit(".", 1)[-1]
    spec = PathFinder.find_spec(lookup, search)
    assert spec is not None, name
    if spec.submodule_search_locations:
        assert all(Path(p).resolve().is_relative_to(root) for p in spec.submodule_search_locations)
    if spec.origin is not None:
        path = Path(spec.origin).resolve()
        assert path.is_relative_to(root), (name, path)
        print(name, path, flush=True)
        return path
    assert spec.submodule_search_locations, name
    print(name, list(spec.submodule_search_locations), flush=True)

def pin(path, expected):
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    assert actual == expected, (path, actual)
    print(actual, path, flush=True)
    return data

pllm = origin("pllm", site)
runtime = origin("pllm.runtime", site, [str(pllm.parent)])
installed = [str(runtime.parent)]
pin(origin("pllm._native", site, [str(pllm.parent)]), "0c363a43b7cca0a7b71477ba0544617d04cf13f0ef24fa4109a4a2e81720b31e")
pin(origin("pllm.runtime.shared_attention_bounds", site, installed), "106070b4ede326ca39de02b2a61c37e43b4714ab0328b805b1dc01c445394dc9")
runtime_modules = ("coefficient_repacking", "host_swap", "benchmark_resources",
                   "shared_mpc", "shared_party", "shared_session")
for name in runtime_modules:
    origin(f"pllm.runtime.{name}", site, installed)
for name in ("numpy", "pytest"):
    origin(name, site)
tenseal = origin("tenseal", ten)
origin("tenseal.sealapi", ten, [str(tenseal.parent)])
pin(origin("_sealapi_cpp", ten), "218c23e6ce1291f5ef91f5db35be19fe6dbe901132366732acdb8895bde51b14")
pin(origin("_tenseal_cpp", ten), "56aa375311ac47ee34c47296f8ccb372b79f42180827f1faee5166d8a4de81f7")
pin(ten / "libtenseal.dylib", "307ceeb8c0f88e9f67fb29526eb14bb05f86721fb83a7c206463b0a19e28b313")
origin("examples", source)
benchmarks = source / "examples/benchmarks"
origin("examples.benchmarks", source, [str(benchmarks.parent)])
for name in ("trained_key", "wide_rope", "share_handoff", "coefficient_pair",
             "qk_precision", "clear_qk", "clear_diagnostic", "linear"):
    origin(f"examples.benchmarks.qwen_bumblebee_{name}", source, [str(benchmarks)])
origin("test_qwen_bumblebee_trained_key", source, [str(source / "tests")])
shared_attention = origin("pllm.runtime.shared_attention", source, [str(source / "python/pllm/runtime")])
attention_bytes = pin(shared_attention, "206598ae6e74e7502426fdd1a0a8f2389c9d573f43b044013980851d8dcb4fdf")
attention_code = compile(attention_bytes, str(shared_attention), "exec")

binding_only = os.environ["BINDING_ONLY"]
assert binding_only in {"0", "1"}
if binding_only == "1":
    assert not {"pllm", "pllm._native", "tenseal", "_sealapi_cpp", "_tenseal_cpp"} & sys.modules.keys()
    print("Binding-only preflight passed; no PLLM or TenSEAL imports.")
else:
    host_swap = importlib.import_module("pllm.runtime.host_swap")
    assert Path(host_swap.__file__).resolve().is_relative_to(site)
    baseline = host_swap.host_snapshot()
    print("Host baseline:", json.dumps(baseline, sort_keys=True), flush=True)
    assert baseline["available_estimate_source"] == "pllm.darwin.HOST_VM_INFO64.rev1.free_count+inactive_count.v1"
    assert baseline["pressure"] == "normal" and baseline["available_estimate_bytes"] >= 3_086_785_888
    name = "pllm.runtime.shared_attention"
    assert name not in sys.modules
    spec = importlib.util.spec_from_file_location(name, shared_attention)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    exec(attention_code, module.__dict__)
    sys.modules["pllm.runtime"].shared_attention = module
    assert Path(module.__file__).resolve() == shared_attention
    import inspect
    assert "independent_units" in inspect.signature(module.SharedKVCache.append).parameters
    for name, root in (
        ("pllm", site), ("pllm._native", site), ("pllm.runtime.shared_attention_bounds", site),
        *((f"pllm.runtime.{name}", site) for name in runtime_modules),
        ("tenseal", ten), ("tenseal.sealapi", ten), ("_sealapi_cpp", ten), ("_tenseal_cpp", ten),
    ):
        module = importlib.import_module(name)
        assert Path(module.__file__).resolve().is_relative_to(root), (name, module.__file__)
    assert sys.modules["tenseal"].__version__ == "0.3.17"
    assert callable(sys.modules["pllm.runtime.coefficient_repacking"].pack_lwes_owned)
    for symbol in ("generated_centered_lift_issue", "coefficient_repacking_extract",
                   "coefficient_repacking_embed", "coefficient_repacking_divide"):
        assert callable(getattr(sys.modules["pllm._native"], symbol))
    runpy.run_module("pytest", run_name="__main__", alter_sys=True)
' -q -x --tb=short -o pythonpath= -o junit_family=xunit1 --basetemp "$SCRATCH" \
    --junitxml "$JUNIT" "$@"
)
```

Verify all selected cases and their distinct aggregate JUnit properties.
Retain the projection's aggregate `generated-v.json` before removing pytest
scratch. Require no report or private staging in either refusal case. Verify
postflight and post-cleanup pressure/swap, processes and owned paths, then
release custody. No fallback or unchanged retry.

Validation at `1fea5fff`: 196 lightweight tests passed, 3 opt-ins
skipped and 31 HE cases deselected; all three exact selectors collected
with their opt-in set. `/bin/sh -n` and both binding-only arms passed in
a clean detached checkout. All six hash checks and expected origins
matched; the checkout and staged copies were removed. Logs:
[`projection`](../target/bumblebee-generated-kv-binding.eU9Z0QDn/projection/binding.log)
and [`faults`](../target/bumblebee-generated-kv-binding.eU9Z0QDn/faults/binding.log).
The generated native K/V packet passed in two clean invocations of
`1fea5fffee179b777ef581d7adcf55c7ceae6e6a` with launcher
`d9e9803c4bb74615ee1298b274e77ceaf67f1e55`. Both real-import invocations
checked all six hashes and origins. Retained evidence:
[`projection/native.xml`](../target/bumblebee-generated-kv-live.tovbT4NV/projection/native.xml),
[`projection/native.log`](../target/bumblebee-generated-kv-live.tovbT4NV/projection/native.log),
[`projection/generated-v.json`](../target/bumblebee-generated-kv-live.tovbT4NV/projection/generated-v.json),
[`faults/native.xml`](../target/bumblebee-generated-kv-live.tovbT4NV/faults/native.xml),
and [`faults/native.log`](../target/bumblebee-generated-kv-live.tovbT4NV/faults/native.log).
After both roles retired, the projection opened V once: **640/640** signed
codes matched; independent FP64 NRMSE was **0.05843388%**, maximum error
over reference RMS **0.20822031%**. Each case measured **16,571,072 B**
framed BFV and 40 positive reply budgets.

| Case | 21 / 22-bit replies | Lift pairs spent / canceled | Signed floors | Inner lift bytes | Sampled aggregate RSS (B) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Projection | 31 / 9 | 5,120 / 0 | 10 | 9,374,720 | 199,294,976 |
| Late V lane | 12 / 28 | 5,120 / 0 | 9 | 9,374,720 | 207,978,496 |
| Swapped V cohort | 13 / 27 | 4,992 / 128 | 9 | 9,140,352 | 218,808,320 |

Each refusal canceled the final V floor, preserved four prior K/V rows
per role byte-for-byte, retired both roles, and emitted neither an
opening nor a report. Wall time was 44.79 s for projection and 83.14 s
for the combined fault invocation. Both roles ran in one process; the
table reports monitored aggregate peaks, without per-role RSS. The
3,086,785,888 B launch floor, 2 GiB ongoing reserve, and 8 GiB sampled
aggregate cap passed. Pressure stayed normal and swap use stayed at
2,294,087,680 B with 92,303,281 cumulative swapout pages through cleanup.
Checkout and scratch were removed, owned processes were gone, and the
exclusive slot was released. See
[`post-cleanup.json`](../target/bumblebee-generated-kv-live.tovbT4NV/post-cleanup.json).
This establishes generated K/V projection and rollback only.

The checkpoint-free pinned V prerequisite extends the same bounded
Q+K reader with a separate **K+V** selection. It binds the same five
embedding rows and layer-0 RMSNorm, K, and V from one verified shard
descriptor. It stages `v_proj.weight` as BF16 `[128,896]` in 16-row
chunks and `v_proj.bias` as BF16 `[128]`, before making immutable FP32
inputs. The separate `pllm.bumblebee.layer0-kv.source.v1` digest cannot
reuse the Q+K or K selection pin. The prepared K/V plan binds that
digest, publisher pins, rows, schedule, dtype and head geometry; the
shared radix admission certifies each BFV product, recombined dot and
bias against signed bounds before the exact-floor K/V handoff can issue
material. V derives its own ring unit and applies no RoPE.

The fixed-geometry, pre-read K/V launch estimate is **4,325,568,968 B**
including 988,097,824 B of shard backing, 2,928,640 B of additional
source staging and hash scratch, a 25% margin, and the same 2 GiB
reserve; this is a quote, not measured pinned RSS or a Q+K+V quote.
Generated checks rejected a Q+K pin, substituted V bytes, invalid V
shape/dtype and validly pinned overflowing V bias before dealer issue.
A generated BF16 source staged through this reader also passed the
late-V refusal and left prior K/V untouched. The scoped non-HE suite
passed 202 tests (3 skipped, 31 deselected).

The publisher config and full-shard hashes cover V. The CPU diagnostic
below supplies a **candidate** K+V selection digest and pinned numeric
evidence. Protected qualification still requires separate independent
pin adoption. Existing pinned QK and INT8 paths retain their previous
selectors and commitments.

**Frozen CPU-only K+V selection and floor25 diagnostic.** Executable and
generated tests: `64d883f6a1d745f3cfb9dc3355a03fcadffc78b6`. The diagnostic
derives a candidate K+V digest from the existing publisher-authenticated
config and shard at revision `7ae557604adf67be50417f59c2c2f167def9a775`.
The transcript hashes the header and bounded BF16 ranges, in order:
five embedding rows, layer-0 input RMSNorm, K weights and bias, then V
weights and bias. The same shard descriptor authenticates the whole file
and stages **470,016 B** of selected tensor bytes, at most **28,672 B**
per tensor read. Identity and inventory checks precede retirement, and
the descriptor is closed before numeric evaluation. The report's
`candidate_selection_sha256` is diagnostic evidence only; protected
K+V still requires a separately supplied, independently reviewed pin.

The 4+1 diagnostic validates four signed BFV product bounds per
projection, checks actual clear product centering and full-word
recombination, and verifies wide and exact-floor lane bounds. K and V
derive their units independently. The 640 V floor25 codes and V
inverse unit must match a scalar integer oracle that re-quantizes the
original BF16-expanded weights, bias and normalized rows without
limbs or planner coefficients. The independent FP64 affine reference
requires NRMSE ≤1% and maximum error/reference RMS ≤5%; failure yields
`accuracy_refusal`, with no fallback. No units, input arrays, codes or
dealer material enter the report. The unchanged **4,325,568,968 B**
protected K/V entry quote conservatively covers CPU-only overlap; no
BFV, provider, network or provisioning runs.

Generated regressions independently compute the ordered digest,
check descriptor closure before analysis, refuse a publisher mismatch
and final-V mutation, withhold the report after a late monitor veto,
and preserve an occupied output. Negative signed floor is checked
explicitly. The focused non-HE suite passed **208** tests (3 skipped,
31 deselected). No pinned checkpoint was looked up or opened.

**Review and later execution:** Independently review the executable diff
from `62361233` and the launcher below. Verify selection order, K/V unit
independence, admission arithmetic, scalar and FP64 references,
aggregate-only report, and monitor handoff before public no-replace
publication. The original `58e50a00` launcher is superseded: its retained
wheel lacks `_open_checked_regular`. Corrected executable
`e24bd59a20a641af0a6616f1985bfbd4fe76a977` moves the unchanged opener and
identity helper to the shared, stdlib-only `checked_file.py`; `source_io`
also reuses them. The launcher binds only that hash-pinned module in memory
and checks the installed reader dependencies. The wheel is unchanged,
and the checkout's `python/` tree stays off Python's import path.
For a separately authorized run, use a clean detached checkout at the
executable pin and the existing isolated `a7574dec` interpreter. Before the real branch,
confirm exclusivity, scratch/report filesystem space, ≥4,325,568,968 B
available memory, normal pressure, and swap-used and cumulative swapout
baselines. Set explicit absolute `CACHE` and fresh absolute `REPORT`
under an existing owned directory; use `BINDING_ONLY=0` only for that
authorized run. Keep the live 2 GiB reserve, 8 GiB sampled aggregate
RSS cap, normal pressure and strictly zero growth in both swap counters
through retirement/handoff, and verify pressure and swap again after
cleanup. Require exit zero and a complete aggregate report; require
`status: pass` for numeric qualification. Stop on refusal or timeout;
confirm process retirement and check for private report staging before
releasing the slot. Default `BINDING_ONLY=1` checks the exact opener,
dependencies, origins and quote without resolving checkpoint paths.
`BINDING_ONLY=1 GENERATED_CHECKS=1` additionally runs the exact-runtime
generated and compatibility selectors with neither `CACHE` nor `REPORT`.
Both branches passed from the clean executable checkout. The generated
branch passed **58 checks** (182 deselected), including all six `clear_kv`
cases, K and Q+K reader/CLI compatibility, and the pinned-K+V
source-refusal controls. The legacy wheel's missing independent-unit KV
append is covered by the separately bound generated native K/V launcher;
the CPU compatibility branch selects no protected KV append. Pytest
reported only an unused asyncio-plugin configuration option with plugin
autoload disabled.

```sh
(
  set -eu
  PYTHON=/Users/blairhudson/workspace/pllm/target/bumblebee-wide-qk.7rZAKeHn/venv/bin/python
  test "$(git rev-parse HEAD)" = e24bd59a20a641af0a6616f1985bfbd4fe76a977
  test -z "$(git status --porcelain --untracked-files=all)"
  unset PYTHONHOME PYTHONPATH HF_HUB_CACHE PYTEST_ADDOPTS PYTEST_PLUGINS
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
  export NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
  export BINDING_ONLY="${BINDING_ONLY:-1}" GENERATED_CHECKS="${GENERATED_CHECKS:-0}"
  /usr/bin/timeout -k 15 120 "$PYTHON" -B -E -s -c '
from hashlib import sha256
from importlib.machinery import PathFinder
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import os, stat, sys, sysconfig

source = Path.cwd()
site = Path(sysconfig.get_path("purelib")).resolve()
assert sys.prefix != sys.base_prefix and sys.version_info[:3] == (3, 13, 15)
assert site.is_relative_to(Path(sys.prefix).resolve())
assert not any(Path(p).resolve().is_relative_to(source / "python") for p in sys.path)
assert [p for p in sys.path if PathFinder.find_spec("pllm", [p])] == [str(site)]

def pin(path, digest):
    data = path.read_bytes()
    assert sha256(data).hexdigest() == digest, path
    return data

dependencies = {
    "pllm/_json_census.py": "446d2f470069bd74a97a3ece6fc9fec90ace0b77b479409b447de081c37980ff",
    "pllm/runtime/bundle_storage.py": "558171d069b9b2c76153adbef4a9d0ce31bc2e670bf865bae9e544bacb4f2455",
    "pllm/runtime/checkpoint_shards.py": "3e16702ec44fdd29ffc87fc951f2a4a0ad7cf323c67ac4add42de0ae0e6cae0f",
    "pllm/runtime/source_io.py": "c0b7103f4d17df9dbe8e0f088493662ec9d294f6c46ddb0eb640125e26506eab",
}
for member, digest in dependencies.items():
    path = site / member
    assert path.resolve(strict=True) == path
    pin(path, digest)

import numpy, pllm
from pllm import runtime
from pllm import _json_census
from pllm.runtime import bundle_storage
assert Path(runtime.__file__).resolve().is_relative_to(site)
assert Path(_json_census.__file__).resolve() == site / "pllm/_json_census.py"
assert Path(bundle_storage.__file__).resolve() == site / "pllm/runtime/bundle_storage.py"
shards = PathFinder.find_spec("checkpoint_shards", runtime.__path__)
assert Path(shards.origin).resolve() == site / "pllm/runtime/checkpoint_shards.py"
source_io = PathFinder.find_spec("source_io", runtime.__path__)
assert Path(source_io.origin).resolve() == site / "pllm/runtime/source_io.py"
name = "pllm.runtime.checked_file"
assert name not in sys.modules and not hasattr(runtime, "checked_file")
assert PathFinder.find_spec("checked_file", runtime.__path__) is None
path = source / "python/pllm/runtime/checked_file.py"
assert path.resolve(strict=True) == path
data = pin(path, "d4cd5280b31eb657b8cf3cd7637866696049bca7172fdcf542ce007ffd79dc8f")
spec = spec_from_file_location(name, path)
reader = module_from_spec(spec)
sys.modules[name] = reader
exec(compile(data, str(path), "exec"), reader.__dict__)
runtime.checked_file = reader

from pllm.runtime.checked_file import _open_checked_regular
assert Path(reader.__spec__.origin) == Path(_open_checked_regular.__code__.co_filename) == path
assert _open_checked_regular.__globals__ is reader.__dict__
assert reader.os is os and reader.stat is stat
assert reader._stat_identity.__globals__ is reader.__dict__
assert hasattr(os, "O_NONBLOCK") and hasattr(os, "O_NOFOLLOW")
from examples.benchmarks import qwen_bumblebee_clear_kv as audit
for module in (numpy, pllm):
    assert Path(module.__file__).resolve().is_relative_to(site)
for module in (audit, audit.key, audit.wide, audit.precision, audit.clear):
    assert Path(module.__file__).resolve().parent == source / "examples/benchmarks"
assert audit.key.linear.REVISION == "7ae557604adf67be50417f59c2c2f167def9a775"
assert audit.wide.radix_kv_resource_quote(
    source_backing_bytes=audit.key.CHECKPOINT_BYTES)["launch_available_bytes"] == 4_325_568_968
assert not {"pllm._native", "tenseal", "_sealapi_cpp", "_tenseal_cpp"} & sys.modules.keys()
binding, generated = os.environ["BINDING_ONLY"], os.environ["GENERATED_CHECKS"]
assert (binding, generated) in {("1", "0"), ("1", "1"), ("0", "0")}
print("Verified isolated checked_file opener and CPU diagnostic binding", flush=True)
if generated == "1":
    import pytest
    assert Path(pytest.__file__).resolve().is_relative_to(site)
    raise SystemExit(pytest.main([
        "-q", "-o", "pythonpath=", "--import-mode=importlib", "-m", "not he",
        "tests/test_qwen_bumblebee_trained_key.py", "tests/test_qwen_bumblebee_query_rope.py",
        "-k", "clear_kv or clear_qk or bounded_trained_entry or bounded_source_digest "
              "or attest_sparse_source or trained_cli_keeps_comparator "
              "or (pinned_radix_kv_generated_source and not late-v)",
    ]))
if binding == "0":
    cache, report = os.environ["CACHE"], os.environ["REPORT"]
    sys.argv = [audit.__file__, "--cache-root", cache, "--output", report]
    if not Path(report).is_absolute():
        raise SystemExit("REPORT must be absolute")
    audit.main()
'
)
```

**Pinned CPU-only K+V result.** One authorized offline invocation used
clean executable `e24bd59a20a641af0a6616f1985bfbd4fe76a977` and launcher
`f68c9415750ba9f6354d0dadd088cd9cfc53930d`. Standalone binding-only
passed first. The retained aggregate is
[`report.json`](../target/bumblebee-clear-kv-live.MJZ7m9bI/report.json),
SHA-256 `8864734bedce3155fdb1cee88f0ab8b0feb27fbfc2b9d13c79ba97486a518fd2`.
For `Qwen/Qwen2.5-0.5B-Instruct` at the revision above, the 659 B config
matched publisher SHA-256
`18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45`
and the 988,097,824 B shard matched
`fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`.
The same shard descriptor supplied 32,288 B of metadata and 470,016 B
of bounded BF16 ranges. The ordered K+V **candidate** is
`4ca4e34c16da5d175781d4bd8bab1af4dae14ff6f9dcef0da90d091142b5d455`.
The diagnostic never adopts it as an execution pin.

K and V derived independent units. Each signed raw product fit modulo
1,073,692,673; recombination, wide lanes and signed floor25 passed:

| Projection | BFV signed-dot bounds, in product order | Recombined dot | Wide lane | Signed floor25 lane |
| --- | --- | ---: | ---: | ---: |
| K | 7,620,762 / 4,413,250 / 7,620,762 / 4,413,250 | 288,262,771,200 | 7,208,712,385,997,759 | 214,836,371 |
| V | 7,686,167 / 3,748,151 / 7,686,167 / 3,748,151 | 244,590,702,080 | 6,315,616,587,431,264 | 188,220,042 |

All **640/640** signed V codes and the V inverse unit matched the
independent full-word scalar oracle. FP64 comparison passed:
**0.31824031% NRMSE** and **1.25433079% max error/reference RMS**
against **1% / 5%** limits. After descriptor retirement and monitored
handoff, the no-replace aggregate was published in a **0.83 s** invocation.
Disk preflight showed 49,404,952 KiB free; headroom was 11,653,070,848 B
at preflight and 11,643,076,608 B minimum in serialized live observations.
Sampled owned aggregate RSS was 83,001,344 B before final observation.
Pressure stayed normal and swap use (2,294,087,680 B) and cumulative
swapouts (92,303,281 pages) were unchanged through handoff and
[cleanup](../target/bumblebee-clear-kv-live.MJZ7m9bI/post-cleanup.json).
Checkout and staging were absent after cleanup, processes retired, and
the slot was released. This establishes pinned CPU evidence only.

**Independent K+V selection attestation.** Source
`b9bb0b1225ff5b7076d86c76cff4ca921878bcfb` independently serializes the
ordered raw BF16 transcript with little-endian `int.to_bytes`, after
publisher authentication and inventory validation. It reads the metadata
and five embedding rows, norm, K and V weights (16-row chunks) and
biases from the same descriptor that authenticated the full shard.
It neither invokes the production digest serializer nor stages FP32 or
accepts an expected selection digest. A final descriptor/membership check
and source retirement precede the resource-supervised, no-replace
aggregate publication. The report contains only the independently
attested digest, publisher/source provenance, and resource and
retirement observations.

Quote: **3,761,767,528 B** launch headroom. It charges 988,097,824 B
of shard backing; 256 MiB for the sole CPU interpreter; 1,339,392 B for
streamed hash, bounded config/header work and one 28,672 B tensor read;
32 MiB for monitoring and reporting; a 25% margin (322,856,776 B); and
the unchanged 2 GiB reserve. No projection, BFV, provider or FP32 oracle
is included. Preserve the 8 GiB sampled owned aggregate RSS cap, normal
pressure, the availability identity, and zero growth in swap-used and
cumulative swapouts through retirement/handoff and cleanup.

Use the corrected CPU launcher above from `f68c9415`, with its four
installed dependency hashes and single hash-pinned `checked_file.py`
binding. In that block replace the checkout pin with the full pin above,
and replace the `qwen_bumblebee_clear_kv` import through `audit.main()` with this
Python tail, retaining the shell closing quote and parenthesis:

```python
from examples.benchmarks import qwen_bumblebee_attest_kv as audit
from pllm.runtime import host_swap
for module in (numpy, pllm, host_swap):
    assert Path(module.__file__).resolve().is_relative_to(site)
for module in (audit, audit.key, audit.key.linear):
    assert Path(module.__file__).resolve().parent == source / "examples/benchmarks"
assert audit.REVISION == audit.key.linear.REVISION == "7ae557604adf67be50417f59c2c2f167def9a775"
assert audit.resource_quote()["launch_available_bytes"] == 3_761_767_528
assert not {"pllm._native", "tenseal", "_sealapi_cpp", "_tenseal_cpp"} & sys.modules.keys()
binding, generated = os.environ["BINDING_ONLY"], os.environ["GENERATED_CHECKS"]
assert (binding, generated) in {("1", "0"), ("1", "1"), ("0", "0")}
print("Verified isolated CPU K+V attestation binding", flush=True)
if binding == "1":
    assert "CACHE" not in os.environ and "REPORT" not in os.environ
    if generated == "1":
        import pytest
        assert Path(pytest.__file__).resolve().is_relative_to(site)
        raise SystemExit(pytest.main([
            "-q", "-o", "pythonpath=", "--import-mode=importlib", "-m", "not he",
            "tests/test_qwen_bumblebee_trained_key.py", "-k", "independent_kv_attestation",
        ]))
else:
    cache, report = os.environ["CACHE"], os.environ["REPORT"]
    assert Path(report).is_absolute()
    sys.argv = [audit.__file__, "--cache-root", cache, "--output", report]
    audit.main()
```

For a separately authorized run, use a clean detached source checkout,
the isolated retained interpreter, fresh owned output and scratch, and
the launcher's 120 s deadline with 15 s kill grace and offline/thread
settings. With `CACHE` and `REPORT` unset, require the standalone
`BINDING_ONLY=1 GENERATED_CHECKS=0` gate. Before the real invocation
require exclusive custody, ≥1 GiB free on scratch/report storage, the
launch headroom above, normal pressure and recorded swap-used/swapout
baselines. Set absolute `CACHE` to the local HF hub root and absolute
`REPORT` to a nonexistent file in an existing owned directory; run
`BINDING_ONLY=0 GENERATED_CHECKS=0`. Require exit zero, a complete
aggregate with `source_retired: true`, the expected publisher provenance,
and passing resource observations. After publication only, compare
`attested_selection_sha256` from that report to
`candidate_selection_sha256` from the earlier CPU report in a separate
process that reads only the two JSON reports. Equality is evidence for
the independent adoption review; nothing writes or arms a protected pin.
Check post-handoff and post-cleanup pressure, both swap counters,
staging and processes before releasing custody; no fallback or unchanged
retry.

Checkpoint-free validation: 218 lightweight tests passed (3 skipped,
33 deselected), including parity with the production and fixture
serializers, same-descriptor reads, publisher refusal, final-range
mutation and snapshot substitution, destination preservation, and late
handoff veto without output. Shell syntax and both isolated binding and
generated modes passed (6 generated checks). The local binding exercise
verified the frozen executable paths against Git in the shared checkout
instead of requiring the unrelated worktree edits to be absent; the
future invocation retains the clean-checkout gate. Independent review
is requested for the serializer, launcher, workload quote and publication
gates.

**Independent attestation result.** One offline invocation from clean
`b9bb0b12` with `b7254a2c` passed the hash/origin and standalone binding
gates, authenticated the publisher config and 988,097,824 B shard, and
published the aggregate after source retirement. It read 32,288 B of
metadata and 470,016 B of selected BF16 (28,672 B maximum tensor read)
and retained zero FP32 array bytes. A separate process then read only
the two published reports:

| Report | SHA-256 |
| --- | --- |
| [CPU diagnostic](../target/bumblebee-clear-kv-live.MJZ7m9bI/report.json) | `8864734bedce3155fdb1cee88f0ab8b0feb27fbfc2b9d13c79ba97486a518fd2` |
| [Independent attestation](../target/bumblebee-kv-attest-live.hFMX2rjH/attestation.json) | `300ca5cafba4e259dab08f11a7488aa6e360edd92d8635ae635e76370060d980` |

The [comparison](../target/bumblebee-kv-attest-live.hFMX2rjH/comparison.json)
recorded `match: true`: both selections are exactly
`4ca4e34c16da5d175781d4bd8bab1af4dae14ff6f9dcef0da90d091142b5d455`.
Independent adoption review approved that exact digest as the mandatory
external pin for the ordered layer-0 K+V BF16 selection at revision
`7ae557604adf67be50417f59c2c2f167def9a775` only. This approval does not
extend to K-only, Q+K, other layers, revisions or token selections. No
pin was installed or passed to a protected run.

Wall time was 1.14 s. Preflight disk had 50,788,780 KiB free; launch
headroom was 11,626,741,760 B, serialized minimum was 11,464,589,312 B,
and sampled peak owned RSS was 71,581,696 B. Pressure was normal and
swap-used (2,285,699,072 B) and cumulative swapouts (92,303,281 pages)
were unchanged through handoff and post-cleanup. The outer zsh EXIT
trap failed on the read-only `status` variable after comparison. Cleanup
was executed separately without rerunning: the detached checkout was
removed, no private staging or validation process remained, and
[post-cleanup](../target/bumblebee-kv-attest-live.hFMX2rjH/post-cleanup.json)
showed 11,165,270,016 B available. See the original
[trap error](../target/bumblebee-kv-attest-live.hFMX2rjH/cleanup.log) and
[verified cleanup](../target/bumblebee-kv-attest-live.hFMX2rjH/cleanup-complete.log);
the exclusive window was released.

For a supervising shell, pass the original exit code into cleanup.
`cleanup_owned` must perform and check owned-path removal, staging/process
checks and post-cleanup telemetry, returning nonzero on any failure:

```sh
finish() {
  trap - EXIT
  command_rc=$1
  cleanup_rc=0
  cleanup_owned || cleanup_rc=$?
  if [ "$command_rc" -ne 0 ]; then
    exit "$command_rc"
  fi
  exit "$cleanup_rc"
}
trap 'finish "$?"' EXIT
```

**Pinned protected K+V packet definition (execution held).** Source
`fe8425dfe93da33a2d8e20db83ca059f4fad8857` defines two opt-in cases,
fault first, with `PLLM_TEST_BUMBLEBEE_PINNED_RADIX_KV=1`:

```
tests/test_qwen_bumblebee_trained_key.py::test_live_pinned_radix_kv[late-v]
tests/test_qwen_bumblebee_trained_key.py::test_live_pinned_radix_kv[projection]
```

Both require `PLLM_BUMBLEBEE_PINNED_KV_SHA256` supplied from the
independent adoption decision above and `PLLM_BUMBLEBEE_PINNED_KV_CACHE`
as an absolute offline cache root. No default, diagnostic report reader,
K/QK fallback or candidate auto-adoption exists. Before any dealer
issuance, the monitored source bridge authenticates the pinned config
and full shard, verifies the ordered K+V selection on the same shard
descriptor, retires the source, and validates the rotary K / identity V
pair on shared activation planes with independent output units. The
plan binds revision, digests, BF16-to-FP32 geometry, tokens
`(9707,11,1495,0,198)`, prefill positions 0–3 and decode position 4:
five 896-wide inputs, two 64-wide K/V heads, and radix-255 floor25.
Per-product BFV, recombination, bias and signed floor-lane admission
precedes provisioning. Each arm uses a fresh session and request.

Each arm requires **40** positive measured reply budgets,
**16,571,072 B** framed BFV, **5,120** one-use lift pairs spent with none
unissued, and **9,374,720 B** counted inner lift traffic. The projection
must consume all ten one-use signed floors and open only terminal V once
after both role owners, their peers and BFV transport retire. It requires
640 signed codes matching the independent full-word integer oracle and
the same FP64 screens. Late final-V lane refusal must finish nine floors,
cancel the tenth floor mask and its 24 carry triples on each role, and
leave four prior inaccessible K/V rows byte-for-byte intact per role.
It must open nothing and leave no public or staged report. Aggregate
fault evidence is eligible only after clean monitored retirement and
handoff. Retain the distinct `pinned_radix_kv` JUnit properties and the
success `generated-v.json` before scratch cleanup.

**Frozen combined launcher.** Apply the edits below to the generated K/V
shell block at `d9e9803c`, retaining its exact interpreter, TenSEAL-only
staging, six hash/origin gates and `shared_attention` overlay. Use clean
detached source `fe8425dfe93da33a2d8e20db83ca059f4fad8857` in the checkout
gate; no wrapper or argument takes a candidate report.

1. Replace the `ARM` dispatch and `SELECTOR` with:

   ```sh
   SELECTOR=tests/test_qwen_bumblebee_trained_key.py::test_live_pinned_radix_kv
   set -- "${SELECTOR}[late-v]" "${SELECTOR}[projection]"
   ```

   Keep `RUN` and its disk check. Wrap the two existing `SCRATCH`/`JUNIT`
   absence checks in `if [ "${BINDING_ONLY:-1}" = 0 ]; then ...; fi`.
   Use separate fresh `RUN` directories for binding and execution.
   Change `PLLM_TEST_BUMBLEBEE_RADIX_KV=1` to
   `PLLM_TEST_BUMBLEBEE_PINNED_RADIX_KV=1`; keep `-x` and the exact
   selectors as shown. Use `finish` above for staging cleanup with
   `cleanup_owned() { rm -r "$STAGING"; }`.
2. After `source = Path.cwd()` add
   `assert not any(Path(p).resolve().is_relative_to(source / "python") for p in sys.path)`.
   Include `clear_kv` in the existing benchmark origin list and
   require each origin to equal `benchmarks / f"qwen_bumblebee_{name}.py"`.
   Require the dedicated test origin to equal
   `source / "tests/test_qwen_bumblebee_trained_key.py"`.
3. After `attention_code = compile(...)`, add these hash/origin gates
   for the retained reader and its sole source overlay:

   ```python
   for name, path, digest, parents in (
       ("pllm._json_census", site / "pllm/_json_census.py",
        "446d2f470069bd74a97a3ece6fc9fec90ace0b77b479409b447de081c37980ff", [str(pllm.parent)]),
       ("pllm.runtime.bundle_storage", site / "pllm/runtime/bundle_storage.py",
        "558171d069b9b2c76153adbef4a9d0ce31bc2e670bf865bae9e544bacb4f2455", installed),
       ("pllm.runtime.checkpoint_shards", site / "pllm/runtime/checkpoint_shards.py",
        "3e16702ec44fdd29ffc87fc951f2a4a0ad7cf323c67ac4add42de0ae0e6cae0f", installed),
       ("pllm.runtime.source_io", site / "pllm/runtime/source_io.py",
        "c0b7103f4d17df9dbe8e0f088493662ec9d294f6c46ddb0eb640125e26506eab", installed),
   ):
       assert origin(name, site, parents) == path
       pin(path, digest)
   checked = source / "python/pllm/runtime/checked_file.py"
   assert origin("pllm.runtime.checked_file", source, [str(checked.parent)]) == checked
   assert PathFinder.find_spec("checked_file", installed) is None
   checked_code = compile(pin(checked, "d4cd5280b31eb657b8cf3cd7637866696049bca7172fdcf542ce007ffd79dc8f"),
                          str(checked), "exec")
   ```

4. Immediately after `if binding_only == "1":` assert the external pin
   and cache variables below are absent. This branch checks code
   bindings only: no PLLM, TenSEAL, pytest, checkpoint or report access.
   At the start of the real `else` branch add this gate and overlay:

   ```python
   import re, stat
   external_pin = os.environ["PLLM_BUMBLEBEE_PINNED_KV_SHA256"]
   assert re.fullmatch(r"[0-9a-f]{64}", external_pin)
   cache = Path(os.environ["PLLM_BUMBLEBEE_PINNED_KV_CACHE"])
   assert cache.is_absolute() and ".." not in cache.parts
   runtime_package = importlib.import_module("pllm.runtime")
   assert Path(runtime_package.__file__).resolve() == runtime
   name = "pllm.runtime.checked_file"
   assert name not in sys.modules and not hasattr(runtime_package, "checked_file")
   spec = importlib.util.spec_from_file_location(name, checked)
   reader = importlib.util.module_from_spec(spec)
   sys.modules[name] = reader
   exec(checked_code, reader.__dict__)
   runtime_package.checked_file = reader
   opener = reader._open_checked_regular
   assert Path(reader.__spec__.origin) == Path(opener.__code__.co_filename) == checked
   assert opener.__globals__ is reader.__dict__ and reader._stat_identity.__globals__ is reader.__dict__
   assert reader.os is os and reader.stat is stat
   assert hasattr(os, "O_NONBLOCK") and hasattr(os, "O_NOFOLLOW")
   ```

   In the binding-only branch use
   `assert not {"PLLM_BUMBLEBEE_PINNED_KV_SHA256", "PLLM_BUMBLEBEE_PINNED_KV_CACHE", "CACHE", "REPORT"} & os.environ.keys()`.
   Change the real branch headroom assertion to `4_325_568_968`.
   For the real branch of a separately authorized invocation, explicitly
   set `PLLM_BUMBLEBEE_PINNED_KV_SHA256` to the reviewed external value
   `4ca4e34c16da5d175781d4bd8bab1af4dae14ff6f9dcef0da90d091142b5d455`
   and `PLLM_BUMBLEBEE_PINNED_KV_CACHE` to the absolute offline cache root.
   Keep both unset for binding-only. The launcher does not supply the
   pin or read either evidence report.

After successful real pytest exit, check both distinct aggregates using
`"$PYTHON" -B -I - "$JUNIT" "$SCRATCH" <<'PY'` with the body below and
closing `PY`. Do this before retiring scratch; save its success JSON
under `RUN` without replacement:

```python
import json, os, stat, sys, tempfile, xml.etree.ElementTree as ET
from pathlib import Path
cases = ET.parse(sys.argv[1]).findall(".//testcase")
assert [case.attrib["name"] for case in cases] == [
    "test_live_pinned_radix_kv[late-v]", "test_live_pinned_radix_kv[projection]",
]
reports = []
for case in cases:
    assert not any(case.find(tag) is not None for tag in ("failure", "error", "skipped"))
    prop, = [item for item in case.findall("properties/property") if item.get("name") == "pinned_radix_kv"]
    report = json.loads(prop.attrib["value"])
    assert report["framed_bfv_bytes"] == 16_571_072 and report["inner_lift_bytes"] == 9_374_720
    assert len(report["reply_noise_bits"]) == 40 and min(report["reply_noise_bits"]) > 0
    assert report["lift_pairs_spent"] == 5120 and report["lift_addresses_cancelled"] == 0
    reports.append(report)
fault, success = reports
assert fault["retained_kv_rows_per_role"] == 4 and fault["final_v_floor_cancelled"]
assert fault["signed_floors"] == 9 and fault["terminal_openings"] == 0 and "signed_v_codes" not in fault
assert success["signed_floors"] == 10 and success["terminal_openings"] == 1
assert success["signed_v_codes"] == 640
assert 0 <= success["nrmse"] <= 0.01 and 0 <= success["max_error_over_reference_rms"] <= 0.05
assert success["complete"]
for scope in (fault["resource_observation"], success["resource_policy"]):
    assert scope["first_failure"] is None and not scope["cleanup_errors"]
    assert scope["maximum_swap_used_growth_bytes"] == scope["maximum_swapout_growth_bytes"] == 0
    assert scope["minimum_available_bytes"] >= 2**31 and scope["sampled_peak_aggregate_rss_bytes"] <= 8 * 2**30
    assert scope["last_observation"]["pressure"] == "normal"
    policy = scope["policy"]
    assert policy["launch_available_bytes"] == 4_325_568_968
    assert policy["ongoing_available_bytes"] == 2**31
    assert policy["aggregate_rss_bytes"] == 8 * 2**30 and policy["allowed_swap_growth_bytes"] == 0
scratch = Path(sys.argv[2])
assert not list(scratch.rglob(".generated-v.json-*"))
report, = scratch.rglob("generated-v.json")
limit = 64 * 1024
with os.fdopen(os.open(report, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
    assert stat.S_ISREG(os.fstat(stream.fileno()).st_mode)
    data = stream.read(limit + 1)
assert len(data) <= limit and json.loads(data) == success
destination = Path(sys.argv[1]).with_name("generated-v.json")
with tempfile.TemporaryDirectory(prefix=".retained-v-", dir=destination.parent) as staging:
    staged = Path(staging) / destination.name
    with staged.open("xb") as stream:
        if stream.write(data) != len(data):
            raise OSError("short retained-report write")
        stream.flush()
        os.fsync(stream.fileno())
    os.link(staged, destination)
```

Use the revised assembled
[launcher](../target/bumblebee-pinned-kv-review.Olf0pxg8/launcher.sh),
SHA-256 `9639e9f2ef949392b26f8fab53ba99a2a187cd5979f97408facb00c06313047a`.
It supersedes the held `aa6e04e9` launcher: the selectors are braced for
zsh, both arms read launch headroom from the nested resource policy
(the fault has no top-level launch headroom), and retention stages a
bounded, flushed report privately before a no-replace hard link.

From clean `fe8425df`, use separate fresh absolute `RUN` directories
under `target/`. Invoke `/bin/zsh "$LAUNCHER"` with:

| Mode | Environment | Action |
| --- | --- | --- |
| Binding | `BINDING_ONLY=1 COLLECT_ONLY=0` | Require pin, cache and report unset; check 11 hashes and origins without importing PLLM, TenSEAL or pytest. |
| Collection | `BINDING_ONLY=0 COLLECT_ONLY=1` | Require pin, cache and report unset; bind both reviewed Python overlays, block native and TenSEAL imports, and collect exactly `late-v` then `projection`. No test runs or report access. |
| Protected | `BINDING_ONLY=0 COLLECT_ONLY=0` | Supply the separately approved external pin and offline cache explicitly; require the preflight and separate authorization below. Run the same ordered nodes with `-x`. |

Shell syntax passed in sh and zsh. [Binding](../target/bumblebee-pinned-kv-review.Olf0pxg8/binding.log)
and [ordered collection](../target/bumblebee-pinned-kv-review.Olf0pxg8/collection.log)
passed with the exact retained interpreter; collection verified the
dedicated test and `clear_kv` origins. No competing validation was found
before the checkpoint-free checks; the temporary checkout and TenSEAL
staging were removed. The [verifier checks](../target/bumblebee-pinned-kv-review.Olf0pxg8/verifier.log)
used the real retained generated fault and projection aggregates, changing
only the node/property labels and quoted launch floor while preserving
the property shapes. They covered both arms, absent and swapped arms,
occupied destination, oversized input, and injected write, flush and
fsync failures; no partial report or private staging remained. The external
pin is approved for the exact selection above. Independent re-review
approved `9391368e` and the launcher hash above before the single
authorized attempt recorded below.

Replace the generated launch floor with **4,325,568,968 B**, retaining
the **2 GiB** ongoing reserve, **8 GiB** sampled owned aggregate RSS cap,
normal pressure and strictly zero swap-used and cumulative swapout
growth. Check exclusive custody and at least 1 GiB free on owned
scratch/report storage, use fresh scratch, same offline/thread limits
and 600 s outer deadline as the generated K/V invocation, and monitor
through retirement/report handoff. Confirm pressure, both swap counters,
process retirement and scratch cleanup before releasing custody. No
fallback or unchanged retry. Both roles remain in one process; no
trained attention, QK composition, or separate-process claim.

Focused checkpoint-free validation: **24 passed**, including generated
source-to-terminal V and source-to-late-refusal, pin rejection,
substitution/overflow and monitored-publication checks. Both exact
pinned selectors collected with cache and digest unset. These preparation
checks did not reopen the checkpoint or use the native validation window.

**Pinned protected floor25 K+V result.** The single offline attempt used
clean `fe8425dfe93da33a2d8e20db83ca059f4fad8857` and the reviewed
`9391368e207e409aaf2ae828b1252a6743249243` launcher, SHA-256
`9639e9f2ef949392b26f8fab53ba99a2a187cd5979f97408facb00c06313047a`.
The separate binding-only gate passed all 11 hash and origin checks.
For revision `7ae557604adf67be50417f59c2c2f167def9a775`, both arms
authenticated the publisher config and full shard (SHA-256
`18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45` and
`fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`)
and checked the ordered K+V range digest
`4ca4e34c16da5d175781d4bd8bab1af4dae14ff6f9dcef0da90d091142b5d455`
on the authenticated descriptor before provisioning. This qualifies the
layer-0 K+V handoff for the fixed four prefill positions and one decode
position above, with both roles inside one process.

| Observation | Late V lane (first) | V projection |
|---|---:|---:|
| Framed BFV bytes | 16,571,072 | 16,571,072 |
| Inner lift bytes (excludes peer envelopes and provisioning) | 9,374,720 | 9,374,720 |
| Lift pairs spent / unused lift addresses canceled | 5,120 / 0 | 5,120 / 0 |
| Signed floors completed | 9 | 10 |
| Positive reply noise (40 replies per arm) | 22–23 bits | 21–22 bits |
| Sampled aggregate owned RSS peak | 209,223,680 B | 203,440,128 B |
| Minimum sampled available memory | 10,624,679,936 B | 10,767,253,504 B |

The fault canceled the final V floor, preserved four prior K/V rows
byte-for-byte and inaccessible per role, opened nothing and left no
output. The projection opened only terminal V after both owners and
peers retired, matching **640/640** signed codes against the independent
integer oracle. Independent FP64 error was **0.3182403% NRMSE** and
**1.2543308% maximum error/reference RMS**, within the 1% and 5% screens.
Both JUnit properties passed the aggregate verifier; the atomic
no-replace retained JSON was byte-identical to the completed projection
report.

Wall time was **84.70 s**. Free disk was 50,721,232 KiB; preflight and
launcher headroom were 11,677,466,624 B and 11,589,042,176 B against a
4,325,568,968 B floor. The 2 GiB reserve and 8 GiB sampled aggregate cap
held. Pressure stayed normal and measured swap-used and cumulative
swapouts stayed at 2,285,699,072 B and 92,303,281 pages through monitored
retirement, report handoff and post-cleanup. The checkout, pytest scratch,
TenSEAL and private report staging were removed; no owned validation
process remained and the exclusive window was released.

Evidence: [native.xml](../target/bumblebee-pinned-kv-live.jCY3BF1j/protected/native.xml)
(`2452c521fb7017452727d8923dc96fbdd0c3350508416eaf9a2fc9448c989549`),
[retained V report](../target/bumblebee-pinned-kv-live.jCY3BF1j/protected/generated-v.json)
(`624bee5eaad2f84b8568bcbcd08fc2ab3ee845e4d432189b87c8abd425ab2903`),
[audit](../target/bumblebee-pinned-kv-live.jCY3BF1j/evidence-audit.json)
and [cleanup](../target/bumblebee-pinned-kv-live.jCY3BF1j/cleanup.log).

**Next integration: score against the projected resident K/V.** The
qualified QK arm's `WideQueryPlan` already certifies the 14 grouped Q
heads against five K rows, and `NativeKeyCache._score_resident` only
reads K. But the constructor currently rejects `query` together with
`projected_kv`, and their exact-floor schedules and peer commitments
are distinct. A retired cache from either qualification cannot be
transferred into the other run. Admit one composed plan, session,
request and generation: reuse `RadixKVPlan` to install `(K,V)` pairs in
place, reuse `WideQueryPlan` for the same K bindings and decode Q, and
bind both operations to the one peer commitment and one exact admission
in `(K0,V0,...,K4,V4,Q4)` order. Bind the Q-ready/score operation to that
composition. Require generation five, no staged K, and the bound
independent floor units for cache K, cache V and Q before scoring.
Send decode Q through the existing Q adapter after the K/V driver,
retaining both role-local owners throughout. No second K projection or
floor, sentinel V, intermediate opening, or import of retired state.
Keep the standalone schedule and legacy INT8 contracts intact.

Both qualified sources share the publisher pins, token rows, norm and
step schedule. The bounded reader currently rejects joint Q/V staging;
the Q+K and K+V digests have different domains and neither covers all
three. For the smallest pinned continuation, verify both existing
ordered commitments under their original domains on one authenticated
shard descriptor: feed the common embedding/norm/K ranges to both
digests and the Q and V suffixes only to their respective digest.
Bind both verified pins and the publisher config/shard to the new plan;
reject if either changes or any range check fails, before dealer
issuance. Stage K and normalize the five rows once; derive the matching
planes in the owned scope. No new combined digest is needed if both
pins are required and verified together. No pin may be inferred from
the other or from a diagnostic.

Start with a generated score-only packet with nonzero independent-unit
V. Verify 70 signed scores and the unchanged FP64 score screen after
both owners retire, with Q/K/V unopened; assert the five K operations
each ran once and each generation takes the typed V append path.
Exercise late V (preserve four prior K/V rows; cancel final V floor,
Q and score material) and late Q (preserve all five; cancel final Q
floor and score material). Both faults retire owners, burn or cancel
remaining material and withhold publication. Add pre-dealer checks for
substituted source/axis/unit/schedule, BFV or recombination/floor bounds,
and signed ring64 overflow. Hold private aggregate evidence through
the monitor join.

The paired single-setup K/V plus existing Q framing quotes **56 replies,
38,563,680 B framed BFV, 8,704 one-use lift pairs and 15,937,024 B inner
lift** per complete arm. Eleven floor slots consume 2,176 mask
elements and 52,224 carry products; the single grouped score triple
has 4,480 elements. Quote the unified owner, inventories, K/V and Q
buffers, generated oracle and report through retirement, with the
checkpoint backing charged once for a later pinned run. Neither
standalone launch floor covers this workload; composed RSS, reply noise
and all-link traffic remain unmeasured. No arithmetic blocker is
evident for score-only composition: the ring64 certificate still
depends on Q and K, while V is independently floor-certified and
resident only. Recheck all certificates in the composed admission
before issuing material.

The first missing operator after this score-only increment is protected
logit conversion and normalization. It needs a conversion from QK's
`S_q*S_k` denominator to the softmax unit with the exact `1/8` factor,
a certified logit range and five-position normalization/weighted-V
accuracy. Decode position 4 must see all five keys; a prefill test
must check causal exclusion separately. Shared additive attention
still assumes common Q/K/V scale; SIGMA's masked Q12 edge and
three-position contract do not accept these independent ring64 units
or five positions. The additive polynomial also requires a certified
`abs(logit) <= 1/2`; a signed ring64 score fit does not prove this.
Certify the converted domain, probability and reciprocal bounds and
the five-term weighted-V accumulator before provisioning; validate
terminal context against integer and independent FP64 references. The
attention context must then feed output projection and the remaining
decoder graph before any full-request claim.

Reproduce the generated aggregate with the verified isolated Python:

```sh
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  "$PYTHON" -E -s -m examples.benchmarks.qwen_bumblebee_qk_precision
```

[Generated aggregate](../target/bumblebee-clear-qk-live.S8riOI8V/generated-radix-weight.json)
SHA-256 `3e76cd520afbbb47ce33981c9449898ce3005c07bcfd72b07ca1709b2e64f07f`.
157 lightweight tests passed; seven opt-in cases skipped. This follow-up
did not reread a checkpoint or run a provider/native/build or occupy a
slot. Composed protected QK with trained resident V, separate-process
custody and full generation remain unqualified.

The installed separate-process path additionally needs authenticated
role transport and one-use role-only phase-zero material delivery. The
existing issuer and role-only importer handle move-only in-memory
material; there is no bounded wire codec and direct authenticated
delivery for those centered-lift endpoints, nor a role-local raw-dot
sink in the separated BFV child. Existing peer session and inventory owners can
consume admitted frames and triples once provisioned. First qualify one
generated lane with the dealer sending each role's fresh endpoint directly
over preassigned role channels. Reuse `material_wire::MaterialPacket`
and reserved reads for bounded native ownership; the masked-wire material
receiver is a precedent, not an importer for centered lift. Bind the
recipient, authenticated peer, session, request, plan, lane, numeric
contract and expiry before single-use import. Wrong role, replay or a
partial transfer burns admission and retires both roles. Prove dealer
retirement before either role takes its local test residue, and both
role retirements before opening terminal output shares. The controller
supervises lifecycle and receives no intermediate residue or endpoint
material. Then connect each BFV role's local sink to its own endpoint
and KV owner; a late-lane refusal must retire the owners and leave the
original cache unchanged and inaccessible. This needs coordination on
shared native owners; it does not require a new BFV or attention route.
Trained attention also needs protected V and a qualified score-scale, softmax and
value path. Independent OT and BFV circuit privacy remain unqualified.

Full-vocabulary noise, distributed conversion, circuit privacy, nonlinear protocols,
head placement, and complete quality and lifecycle measurements remain missing.
**Complete decoder: absent. Serving rank: unresolved.**

<a id="puma"></a>
### 6. PUMA

**Primary source.** *PUMA: Secure Inference of LLaMA-7B in Five Minutes*, [arXiv:2307.12533v3](https://arxiv.org/abs/2307.12533v3).
The [cached PDF](../papers/puma.pdf) has SHA-256 `84c82810a16be95b41200ba8e0071c39a8cadb15a45008ff8e75e295e0960973`.
Its arXiv stamp identifies v3, 26 September 2023, while the title page dates the manuscript 27 September.
This audit resolves the version directly from those bytes without changing the older unversioned manifest entry.
Relevant locators are the threat model on p.4, §§4.3–4.5, pp.5–6, and §5.4/Table 6, p.9.

**Executable scope and differences.** [`PumaThreePartyDecoder`](../python/pllm/protocols/__init__.py#L377-L379) and registry entry `PumaSharedKvState` are pending interfaces.
No PUMA-specific executable implementation appears in the inspected inventory.

The source uses three-party replicated sharing and permits semi-honest corruption of no more than one computing party.
It protects both the model and client input under that honest-majority assumption.
Its evaluation uses ring64 fixed-point arithmetic with 18 fractional bits and protected truncation.
Those operations differ from PLLM's W8A8/ring32 decoder and client-local nonlinear computation.

**Measurements and missing contracts.** The primary paper supplies generation examples and author-reported LLaMA-7B costs in its own workload.
The title's five-minute result does not establish sustained decoding throughput under the proposed contract.
No local PUMA execution, numerical comparison, resource measurement, or measured failure exists in the inspected evidence.

Three-party transport, replicated arithmetic, secure embedding, nonlinear approximations, state transitions, and output disclosure all need executable contracts.
Exact parity or a predeclared quality criterion and complete lifecycle measurements remain missing.
**Complete decoder: absent. Serving rank: unresolved.**

<a id="nexus"></a>
### 7. NEXUS

**Primary source.** *Secure Transformer Inference Made Non-interactive*, [NDSS 2025](https://www.ndss-symposium.org/wp-content/uploads/2025-868-paper.pdf).
The [reviewed PDF](../papers/r21-nexus.pdf) has SHA-256 `c809182345f27f76e21d983d97dffa0d086dbcd17dabc265f0df9fb6ca9b70f2`.
Locators are §II.A, p.2, §III, §IV/Algorithm 2, p.7, softmax on p.8, and Appendix D, p.17.
On p.8, Equation (4) defines normalized exponentiation.
The following unnumbered formula supplies repeated squaring, so the two locators must not be conflated.

**Executable scope and differences.** [`PackedEncryptedSoftmax(method="repeated_squaring")`](../python/pllm/nonlinear/__init__.py#L25-L49) supplies only a bounded CKKS operator.
[`ckks_softmax.py`](../python/pllm/runtime/ckks_softmax.py) uses a public shift of `1/8` and three unrelaxed reciprocal iterations.
Inputs must lie in `[-1/8,1/8]`, and widths are at most 32.

The original uses client/server HE with model and input privacy against a static semi-honest adversary.
Its secure Argmax output differs from complete logits for arbitrary local sampling.

The local operator has no bootstrap, protected attention, private persistent state, or decoder token loop.
Its framing does not establish circuit privacy, authenticated transport, or malicious-result verification.
[`NexusNoninteractiveTransformer`](../python/pllm/protocols/__init__.py#L246-L248) remains pending.

**Measurements and missing contracts.** The [two-profile synthetic cohort](../docs/evidence/research-encrypted-softmax-cost.json) checks 738 approximate outputs across eighteen fresh processes.
At width 32, each profile uses 260.19 MB setup frames and 25.19 MB online frames for three rows.
These are operator bodies, not whole-request wire traffic or RSS.

The [clear range audit](../docs/evidence/research-encrypted-attention-range-qwen25.json) rejects all 48 inspected positions before encrypted candidate execution.
That result rejects this local range, not NEXUS.
Complete ciphertext coverage, source-compatible approximation bounds, refresh, output functionality, state, and matched quality and resource measurements remain missing.
**Complete decoder: absent and locally unadmitted. Serving rank: unresolved.**

<a id="thor"></a>
### 8. THOR

**Primary source.** *THOR: Secure Transformer Inference with Homomorphic Encryption*, [ePrint 2024/1881](https://eprint.iacr.org/2024/1881).
The [cached PDF](../papers/thor.pdf) has SHA-256 `ddb57004b56ee8e00beffc4f563fd0921242753fda6c704065d4900b792439cd`.
The checked primary record reports CCS 2025 and revision 12 September 2025.
The cached PDF's exact revision correspondence remains unspecified.

Locators are §§3–4, §5.1/Algorithm 3, pp.9–10, §6.1, p.10, §7, pp.11–13, and Appendix C.
In this text, §6 describes the system and §7 supplies evaluation.

**Executable scope and differences.** `PackedEncryptedSoftmax(method="square_normalize")` uses THOR's degree-15 exponential and square/normalize structure.
It fixes `delta1=1`, `delta2=2`, narrow input bounds, and unrelaxed reciprocal iterations.
It omits the source's general relaxation schedule, matrix layouts, and bootstrapping.
The current backend cannot bootstrap CKKS.

Source §6.1 states input privacy against an honest-but-curious server and keeps decrypted results with the secret-key owner.
That statement alone does not establish model confidentiality or malicious-result verification.
Source §6.2 puts embedding calculation at the client.
The audited evaluation concerns BERT, so an autoregressive decoder needs an explicit functionality adaptation.
[`ThorHomomorphicTransformer`](../python/pllm/protocols/__init__.py#L261-L263) remains pending.

**Measurements and missing contracts.** The same [two-profile cohort](../docs/evidence/research-encrypted-softmax-cost.json) supplies bounded THOR-derived measurements.
Its numerical identity differs from the NEXUS-derived profile, so operator timings do not establish a general winner.
The accepted family manifest supplies separate bounded replay and decoder rejection.
The [range audit](../docs/evidence/research-encrypted-attention-range-qwen25.json) is a clear-input rejection, not a THOR system failure.

Source-compatible packing, approximation and refresh schedules, embedding ownership, complete decoder state, output semantics, and lifecycle measurements remain missing.
**Complete decoder: absent and locally unadmitted. Serving rank: unresolved.**

<a id="cachemir"></a>
### 9. CacheMir

**Primary source.** *Cachemir: Fully Homomorphic Encrypted Inference of Generative Large Language Model with KV Cache*, [arXiv:2602.11470v1](https://arxiv.org/abs/2602.11470v1), 12 February 2026.
The [reviewed PDF](../papers/cachemir.pdf) has SHA-256 `67db77545b62a4ec0f6906706b947492e6d1bcd9a37b84e5afc32445b41c98e7`.
Locators are §§2.2–2.3, pp.3–4, §4 packing, §5 cache maintenance, §6 bootstrapping placement, and §7, pp.10–12.

The reviewed contribution concerns encrypted KV maintenance and cache-aware bootstrapping.
It does not substantiate the rewrite plan's “multi-token prediction” inclusion rationale.
The selected method remains CacheMir.

**Executable scope and differences.** The [CKKS cache experiment](../docs/evidence/framework-study/README.md#encrypted-cache-and-affine-lookup)
executes interleaved encrypted K/V append and attention across both packing boundaries on a generated fixture.
The complete persistent decoder-state interface remains pending.

The paper assumes a semi-honest client and server, private client input, and a server-held proprietary model.
Its approximate RNS-CKKS representation, encrypted cache layout, and ciphertext refresh differ from exact client-held W8A8 state.
The reference reuses the layout from PLLM's clear implementation and evaluates it on CKKS ciphertexts.

**Measurements and missing contracts.** Source §7.1 measures modules to estimate end-to-end runtime.
It estimates baseline costs from operation counts and measured primitive costs.
Those author-reported estimates are not matched complete-request observations in PLLM.
The [local report](../docs/evidence/framework-study/cachemir-encrypted-interleaved-cache.json)
records bounded append and attention time and dense-oracle slot errors.

Trained geometry, cache-aware refresh, output disclosure, and complete prefill/decode behavior remain missing.
Approximation quality and complete client/provider lifecycle measurements are also necessary.
**Complete decoder: absent. Serving rank: unresolved.**

<a id="rosetta"></a>
### 10. ROSETTA

**Primary source.** *ROSETTA: Efficient and Accurate Privacy-Preserving LLM Decoding via Hybrid CKKS/TFHE Evaluation*, [arXiv:2609.16915v1](https://arxiv.org/abs/2609.16915v1), 15 September 2026.
The [reviewed PDF](../papers/rosetta.pdf) has SHA-256 `b4c7195d32808881b2da8b3a6876b571d8215bbc02aaafaa78ef327aa27fb4e8`.
Locators are §2.4, p.5, §§3.1–3.3, §4, and §§5.1–5.4, pp.10–13.
This audit cites the reviewed preprint without substituting a later proceedings version.

**Executable scope and differences.** The [BFV lookup experiment](../docs/evidence/framework-study/README.md#encrypted-cache-and-affine-lookup)
selects among encrypted affine candidates by conditionally rotating the encrypted accumulator.
The CKKS/TFHE conversion and assignment interfaces remain pending.

The source uses approximate CKKS arithmetic, TFHE segmented lookup, scheme conversion, and scheme-aware operator selection.
Its client/server model assumes honest-but-curious parties, confidential model weights, private input, and public architecture.
The reference uses BFV SIMD rotations and receives encrypted index bits and local coordinates directly.

**Measurements and missing contracts.** Source §5.1 uses measured module costs to estimate end-to-end runtime.
Section 5.3 reports one decode iteration without prefill.
Section 5.4 evaluates model quality through ciphertext-aligned plaintext functions.
These scopes do not establish matched encrypted complete-request costs or PLLM quality.
The [local report](../docs/evidence/framework-study/rosetta-encrypted-affine-lookup.json)
records exact agreement with a 16-cell fixed-point profile and error against the true reciprocal.

Bidirectional scheme conversion, source-profile lookup precision, scheme selection, trained encrypted KV state, and complete token feedback remain missing.
Full-request timing, traffic, quality, and synchronized role-memory measurements are also necessary.
**Complete decoder: absent. Serving rank: unresolved.**

## Common gates before a ten-system ranking

Every row needs the following contracts under a new frozen version of [COMPARISON-CONTRACT.md](COMPARISON-CONTRACT.md).
Existing artifacts retain their original contracts.

1. **Source and implementation.** Bind the reviewed source, independent implementation, build, component composition, and every departure from the source.
2. **Functionality.** Cover lookup, all model operations, output disclosure, prefill, repeated decode, and persistent state.
   Compare logits where the output contract permits them, active KV, positions, history, pending tokens, and sampling randomness.
   Specify EOS, continuation, cancellation, replay, failure retirement, and acceptance after verification.
3. **Numerical behavior and quality.** Bind representations, scales, rounding, overflow, approximation ranges, and ciphertext precision.
   Use exact comparison where justified, or freeze a task-quality criterion before cost comparison.
   Token agreement alone does not establish complete state equality.
4. **Security.** Name protected assets, actual roles, allowed collusion, preprocessing trust, leakage, channels, randomness, and integrity guarantees.
   Keep public-weight, private-model, verified, and semi-honest comparison classes visible.
5. **Complete measurement.** Fix checkpoint, prompts, output allowance, repetitions, hardware, provider capacity, and each party's shared 100/40 Mbps access limits.
   Freeze round-trip delay and the initial placement of checkpoints and artifacts.
   Measure public setup, private preparation, prefill, decode, and cleanup for cold-client and warm-public cases.
   Report admission-to-first-token time, prefill time, later-token throughput, directional client traffic, all-link traffic, CPU, and provider count.
6. **Memory eligibility.** Measure the complete client and every helper through finalization.
   Apply the maximum observed client peak to the 256 MiB, 2 GiB, and 16 GiB host-memory tiers.
   Keep device memory and the High-GPU profile separate.
   Measure phase and lifecycle peaks for every role and host, including idle state and setup owners.
   Calculate simultaneous aggregates from synchronized observations rather than sums of unrelated peaks.

No row currently passes all six gates.
Missing measurements remain unknown rather than zero, and admission estimates remain distinct from observed memory.
The defensible present result is a source-qualified coverage audit with bounded adaptations and explicit implementation gaps.
A ten-system performance ranking requires further independent implementation, qualification, and matched measurement.

## Read-only validation

The audit resolved all 67 local link occurrences, including section and source-line anchors.
All sixteen linked JSON documents parsed successfully.
HTTP HEAD requests returned status 200 for all ten external primary-source links.
Those responses establish link availability, not fresh identity of the linked PDF bytes.
The PDF and installed-file comparisons above supply the separate byte-identity checks.
