# Rust HE backend qualification

Review date: **17 October 2026**. Status: **bounded Poulpy qualification approved; eager-key profile blocked before allocation; no HE execution**.

**Current OpenFHE decision (15 November 2026):** pinned generic dependency/Rust FFI bounded prototyping and separately reviewed, resource-admitted primitive qualification permitted; no production/full-model, numeric or security adoption. See §1.3 for funding and admission conditions. The 4 November review-only restrictions (§1.1), single-counter study (§1.2) and Poulpy decisions remain historical records, not new absolute prohibitions.

## 1. Decision

**Poulpy v0.9.0 is the strongest native-Rust CKKS candidate found in this review. It already contains CKKS bootstrapping, including public component stages, sparse-secret encapsulation, and Apple-silicon CPU support.** A claim that Rust has no CKKS bootstrap would be incorrect for the inspected current sources. However, Poulpy uses **bivariate power-of-two torus arithmetic, not the papers' RNS prime chains**. It is a candidate for an explicitly approved backend adaptation, not an already qualified source-profile replacement.

**TFHE-rs v1.8.1 supplies a useful mature native-Rust primitive family, including blind rotation of an existing encrypted GLWE accumulator.** Its low-level capabilities exceed a public-LUT-only interface. It does not supply the CKKS half or establish ROSETTA's complete conversion protocol.

No inspected candidate is admitted here as a complete, mature, source-matching native-Rust backend for all four methods. The remaining gaps are specific below; this is not a claim about every Rust library or unpublished implementation.

**Approved bounded slice:** qualify one ciphertext-only CKKS refresh chain using Poulpy's existing degree-65536 preset, with independent PLLM ownership, layout, precision and capacity checks. User subsequently approved the pinned generic dependency for this bounded torus-only qualification, two sequential refreshes, one thread and an 8-GiB full owner ceiling. **Admission now rejects the straightforward eager-key implementation: prepared automorphism keys alone need 29.78 GiB.** See §8.1 and the [admission implementation](../../benchmarks/native/poulpy_refresh/README.md). Full source-system reproduction remains blocked; torus-to-source-method mapping and Lattigo adoption are not approved.

Already approved by the user: **Apple-M CPU development and Qwen2.5-0.5B as the common model**. These do not need to be requested again. They do not approve Lattigo, a particular Rust dependency, changed cryptographic parameters, or an unexamined nonlinear/conversion algorithm. Qwen is the common-workload adaptation; the original BERT and source-decoder obligations remain identified in the existing contracts.

The subsequent [staged owner-bound review](poulpy-staged-owner-bound.md) retains
the same parameters and 8 GiB ceiling. One seven-key allocation policy already
exceeds that ceiling by 23,911,744 bytes. The tighter matrix-aware policy has no
complete allocator-inclusive bound. This is source-only admission evidence;
no encrypted refresh has run, and parameter-security and numerical re-entry
qualification remain open.

This review supplements [encrypted-computation-contracts.md](encrypted-computation-contracts.md) and [encrypted-inference.md](../reproduction-contracts/encrypted-inference.md). Their Lattigo recommendations were proposals. See [source citations](rust-he-backend-sources.json) and `benchmarks/native/poulpy_refresh/` for the admission calculation and oracle.

### 1.1 OpenFHE candidate-direction approval — 4 November 2026

**Historical decision record.** The review-only grant and implementation prohibitions in this subsection describe 4 November; the user's 15 November choices in §1.3 supersede those permission limits only. Source findings and unresolved qualification gates remain applicable.

**User choice and scope.** The user approved reviewing generic **OpenFHE v1.6.1**, commit `b59e1f291965f14fbee5172cd83a20f5b856204f`, as a foreign candidate for shared THOR/CacheMir primitives through Rust. This is an exception to the native-Rust preference **for candidate direction only**: **candidate direction approved; adoption/implementation unapproved**. It grants no dependency addition, installation, build, Rust wrapper, code or execution. Permission to recover source mathematics is not a backend grant; paper runtimes remain reference oracles only, not implementation dependencies. No Poulpy historical approval or blocked result is superseded.

**Implemented primitives, not qualified behavior.** The pinned [`cryptocontext.h`][O8] and [`ckksrns-fhe.cpp`][O9] provide standard complex-slot RNS-CKKS encoding/arithmetic, two-component automorphisms (rotations/conjugation), and an implemented ciphertext-only bootstrap evaluation API, with client-side key generation. Complex decode must explicitly select `COMPLEX`. Bootstrap requires `HYBRID`. `FIXEDMANUAL` permits delayed rescale but does not eliminate internal automatic scale/level adjustments; the exact THOR operation trace still needs proof. Source-profile complex-refresh preservation and error remain **UNRUN**. Bootstrap can return an input clone when capacity does not improve: invocation alone is not evidence of actual refresh. The v1.6.1 uniform-ternary decryption fix **#1364** is an [upstream release claim][O-release], not a local regression result. A mutable release tag is not binary attestation; the immutable source pin does not identify a built artifact.

In the same [pinned `src/pke/lib/scheme/ckksrns/ckksrns-fhe.cpp`][O9],
`EvalBootstrap` with `BTSlotsEncoding=true` selects `EvalBootstrapStCFirst`.
The ordinary full-slot (`slots=M/4`, with `M` the cyclotomic order) path performs
CtS, conjugate sum/difference, two Chebyshev evaluations and two double-angle
chains, monomial recombination, then StC. StC-first's imaginary branch runs only
when `GetCKKSDataType()==COMPLEX`; matching precompute/setup and `flagPack` are
part of that path's contract. Sparse `COMPLEX` currently also uses **two**
ciphertext approximation branches, versus one for `REAL`. Two internal branches
alone do not prove correctness for arbitrary paired payloads. Required material
includes `M-1` conjugation and bootstrap rotation keys, plus `M-4`/`M-2` switching
keys for `SPARSE_ENCAPSULATED`; multiplication/relinearization material remains
additional to these in the full key graph. Pre-normalization by `N`, the
secret-distribution-dependent CtS overflow bound, coefficient table, and scalar/
correction restoration all matter. Clone-return tower-count checks do not prove
usable capacity restored; `FIXEDMANUAL` can change noise degree.

**Conditional paired qualification.** For packed `z=x+i*y`, require output in
the **same ordered `(x,y)` channels**, joint component-error bounds on jointly
perturbed admitted domains (no independence assumption), and actual restored
level, scale, noise degree, keys and full operation trace—not a bootstrap label
or one-real-operation pricing. The [THOR audit's paired-channel caller analysis](../../docs/research/thor-multiblock-indexing-audit.md)
retains `z+conj(z)=2Re(z)` and `i*(conj(z)-z)=2Im(z)`: pre-GELU packing has a
preceding half, residual packing does not; no implicit normalization is allowed.
This extends primitive evidence only, not a THOR-qualified profile or source run.

**Exact basis/profile still unresolved.** `CCParams`/`GenCryptoContext` [generate Q][O10] and [P/derived CRT tables][O11], rather than accepting arbitrary ordered source Q/P arrays. Lower-level `CryptoParametersCKKSRNS`/`ILDCRTParams` can represent explicit Q, but `PrecomputeCRTTables` generates P; equality with source P is unknown. Reversing source Q and separating P require proofs of basis order, roots, rounding and HYBRID partition semantics, not a list reversal alone. This establishes neither adapter feasibility nor impossibility. The [THOR audit](../../docs/research/thor-multiblock-indexing-audit.md) recovered **30 Q + 4 P, 1759 total bits** from an artifact; binding to the evaluated run remains missing. CacheMir's released v0.1.2-ae caller requests residual Q14/P4; conditional Standard/PREC64 construction yields bootstrap Q29/P4, not P5. Paper descriptions of 13 usable levels and 15 bootstrap depth do not establish the evaluated N=65536 manifest or OpenFHE depth equivalence.

**Reuse and funding boundary.** Reuse or extend shared `Budget`, `OriginalSourcePlan`, `PrimitiveAttempt`, move capsules and level-DAG contracts; their existence does not establish HE debit coverage. [`shared_allocation::Budget`](../../crates/pllm-garble/src/shared_allocation.rs) limits **each counter to 64 MiB**, not the global host or RSS. The pinned [`PKERNS::EncryptZeroCore(publicKey, params)`][O12] retains two public-key polynomials while `v`, `e0`, `e1` are populated: a coefficient-payload floor is `N*w*(2*Lpk + 3*ell)`, where `Lpk` is retained key limb count and `ell` is encryption limb count. With `N=65536`, `w=8`, and `Lpk=ell`, THOR Q30 gives **75 MiB**, CacheMir full bootstrap Q29 **72.5 MiB**, and residual Q14 **35 MiB**. The residual figure assumes a residual-sized retained key; a full-basis key increases it. These exclude P and other live owners. Nonfit follows **only if the full-basis route is charged to one original counter**; the actual HE root binding is unselected. Neither cap changes nor counter splitting are authorized; total actual peak is unknown.

Missing admission proofs include complete physical capacities, caches, aliases, scratch and overlap; exception-path funding, scoped payer and opaque foreign-owner custody; and expanded-length bounds checked **before Cereal allocation/deserialization**. Byte-payload accounting is neither physical RSS coverage nor erasure. Required guards must retain original source/work custody through foreign calls, failures and destruction; caller byte labels cannot supply that authority.

**Security and disclosure remain independent gates.** The parameter generator's `HEStd_128` check includes actual QP for HYBRID; it does not prove security of the full key graph. Preserve sparse-secret laws, encapsulation relationships, source parameter differences and **sigma 3.2 versus `3.19f`** explicitly. Unbounded sampling paths still require a bound/refusal design: three provider attempts do not cap all RNG work, and no Maverick-32 allowance transfers here. [CacheMir §2.3](https://arxiv.org/html/2602.11470v1#S2.SS3) requires privacy of **client input and server weights**, while the client holds the secret key. IND-CPA and client-side decryption noise flooding do not establish circuit privacy. The experimental [CKKS noise-flooding mode][O13] does not provide a supported bootstrap composition. THOR's exact privacy clause remains unresolved; no public-weight adaptation is selected.

**Before any backend implementation:** obtain an explicit grant plus complete profile, numerical, funding, custody and security proofs. Pin transitive dependencies/notices and qualify C++ ABI, exception containment and Apple-Silicon artifacts. Any later approved build must use standard uv/Maturin commands and ordinary tests; no bespoke build wrappers, evidence archives or copied source trees. This update is documentation/source review only: no execution or local cryptographic result.

### 1.2 Bounded single-counter feasibility study

**Historical single-counter scope.** The study below preserves its original arithmetic, tables and disposition under one 64 MiB counter. See §1.3 for the later permission to propose a separate whole-HE reservation; this study establishes neither its upper bound nor an absolute prohibition on that route.

**Disposition: NO ADMISSIBLE ROUTE ESTABLISHED.** This is a static-only study
under one unchanged **64 MiB original `Budget` counter**, not an execution,
numeric, security, capability or backend-adoption grant. No splitting, rerooting,
new issuer, cap increase or smaller invented profile is permitted. Historical
approvals and results above and below remain unchanged.

**Source authority only:** OpenFHE **v1.6.1**, commit
`b59e1f291965f14fbee5172cd83a20f5b856204f`. Existing [O12] pins
`src/pke/lib/schemerns/rns-pke.cpp`, both `PKERNS::EncryptZeroCore` overloads;
[O9] pins `src/pke/lib/scheme/ckksrns/ckksrns-fhe.cpp`, specifically
`EvalBootstrapSetup`, `EvalBootstrapKeyGen`, `EvalBootstrapPrecompute` and
`EvalBootstrap`. [O8] supplies context/API ownership, [O10] generated Q and
[O11] generated P/CRT tables. These locators establish inspected source
authority only, not a built artifact, security qualification or admission.

Let `B=N*w`, with `N=65536`, `w=8` bytes per stored coefficient, so
`B=0.5 MiB` per polynomial limb. `Lpk` is retained public-key Q limb count,
`ell` encryption Q limb count, and `Ls` retained secret-key limb count.
The following three candidates exhaust this study; floors are coefficient
payloads, never complete physical-capacity upper bounds.

| Candidate | Source-derived simultaneous payload floor | Static disposition under the same counter |
| --- | --- | --- |
| Full-basis public-key encryption | O12 retains two Q30 public-key polynomials and populates `v`, `e0`, `e1`, each at Q30: `B*(2*Lpk+3*ell)=75 MiB` for `Lpk=ell=30`. Plaintext, P, context, keys other than these two polynomials, scratch, outputs and expression overlap are additional. | **REJECT same-cap route:** unavoidable floor already exceeds 64 MiB. |
| Reduced-level public-key encryption, full retained Q30 key | O12 clones `p0` and `p1` when `ell != Lpk`; these coexist with retained full-basis key and `v/e0/e1`. Floor `B*(2*Lpk+5*ell)=30+2.5*ell MiB` for `Lpk=30` on this basis-difference branch. `ell>=14` already exceeds 64 MiB. | Lower entry basis is source-supported but does **not** shrink retained key. Below that rejection threshold, complete BERT entry/refresh schedule and full upper bound are **MISSING**; level/numeric departure remains unapproved. No fit established. |
| Client secret-key encryption overload | O12 retains secret at `Ls`, samples `a/e` at `ell`, and clones `s` into `scopy` on basis difference. Conservative floor `B*[Ls+2*ell+I(ell!=Ls)*ell]`; outputs and expression temporaries are additional. | **Not an admitted route.** Key, disclosure and encryption-contract changes require separate review. Public/evaluation material cannot be assumed to disappear; complete whole-BERT bound and admission proof are missing. |

No candidate proves whole-BERT fit. A smaller floor is not admission, and
changing encryption overload does not qualify an altered key or privacy contract.

| Owner / phase | Required simultaneous lifetime and bound |
| --- | --- |
| Context generation/import and retention (O8/O10/O11) | All Q/P parameters, roots, CRT tables/caches, backing capacities and generation/import overlap, including retained foreign/static aliases. |
| Complete key graph: generation, import and evaluation (O8/O9/O12) | All actual rotation keys, conjugation `M-1`, relinearization and bootstrap keys; optional `SPARSE_ENCAPSULATED` switching keys `M-4`/`M-2`. Include client secret/public material and all-role construction, serialization and import overlap; do not count only encryption samples. |
| Bootstrap setup/precompute and retention (O9) | Retained `m_bootPrecomMap` contents plus construction temporaries and old/new table overlap. Setup is not a zero-cost phase preceding admission. |
| Encryption, every encoder/readout operation and refresh | Distinct live ciphertext/plaintext backings and aliases, extended bases, scratch and expression/output overlap at actual source-defined phases. |
| Transport, failure and retirement | Expanded serialization/deserialization buffers before parsing, exception/cancellation cleanup, partial results and last-alias/destructor overlap; preserve original source/work payer throughout. |

**Specific precompute rejection, not a universal bootstrap bound:** in O9's
full-slot `levelBudget=(1,1)` branch, two `s*s` complex matrices coexist.
For `s=32768` and the **assumed ABI coefficient width of 16 bytes per complex
coefficient**, `2*s*s*16 = 32 GiB` of coefficient payload alone exceeds 64 MiB.
This is conditional static arithmetic for that branch and width assumption,
not a measured ABI size or a claim about every bootstrap branch. Other branches
have **UNKNOWN complete upper bounds**; they are not thereby admitted.

Any hypothetical survivor must fix entry/output ordered bases, scale and noise
degree, preserve ordered paired channels and cover both complex approximation
paths. Exclude clone-return as refresh evidence and establish restored usable
levels composed through **all twelve BERT layers, residual joins, pooler Tanh and
task head**, not a toy refresh. Compute peak as the maximum sum of **distinct
live backings**, plus scratch, construction, serialization/deserialization,
exception, cancellation and last-alias overlap; deduplicate only proved aliases.
Existing `Budget`, source/attempt, level-DAG and transport seams do not grant HE
authority, custody coverage or backend-issued capabilities.

**Finite stop rule:** inspect only O8–O12 and directly needed pinned callees for
these three candidates. Stop a route at unavoidable overflow or missing
whole-BERT/admission proof; do not parameter-sweep or invent a smaller profile.
The valid hard stop is **NO ADMISSIBLE ROUTE ESTABLISHED**, not universal
impossibility. This study stops there; no native/build/test/install/model/import,
AST, probe or formatting execution supplies evidence.

The [THOR execution contract §7](thor-execution-contract.md#7-prompt--artifact--acceptance-checklist)
staging remains binding: stage A first needs an approved concrete qualification
profile, security/disclosure and complete admission/custody contracts, finite
commands/budgets and independent review. Paired-refresh/restored-capacity
measurement is an **output of separately authorized A**, then a prerequisite
for whole-BERT stage B along with B's full source/numeric/owner/SDK gates.
**At this study's close, both A and B remained UNAPPROVED; task/checkpoint remained unselected.** See §1.3 for the later bounded primitive-qualification permission, not whole-BERT approval. No
numeric, security, admission or custody condition is relaxed. Freeze this file
and the THOR execution contract for independent Astra review.

### 1.3 User decision record — 15 November 2026

**New permission, bounded scope.** The user's structured answers permit generic **OpenFHE v1.6.1**, commit `b59e1f291965f14fbee5172cd83a20f5b856204f`, as a dependency through Rust FFI for bounded prototyping and separately reviewed, **RESOURCE-ADMITTED primitive qualification**. This supersedes §1.1's review-only/no-implementation permission boundary; it does not authorize production adoption, full-model execution, paper upstream runtimes, or numerical/security adoption. Generic OpenFHE library primitives are allowed; PLLM must independently implement paper algorithms through shared, method-neutral contracts. No new numerical fit, qualification, admission or execution result is claimed here.

**Funding choice, not established fit.** The original **64 MiB source/streaming budget remains unchanged**. A **separate explicit whole-HE reservation with a proven complete bound** is permitted; it is not counter splitting, rerooting or an exclusion of foreign owners. The §1.2 **75 MiB coefficient-payload floor is not an upper bound**, and rejection under the old single-counter study is not an absolute prohibition on this separately funded route. No complete HE bound or fit is established. Preserve the trained resource policy exactly: **24 GiB LAUNCH available floor / 16 GiB ONGOING available floor / 8 GiB SAMPLED AGGREGATE RSS ceiling / zeroSwap**. These host observations do not replace owner funding, prove physical bounds or authorize weakened RSS/swap rules.

**Before RESOURCE-ADMITTED entry.** Prove pricing and custody for the whole foreign lifetime: allocations and backing capacities, thread stacks, mappings, retained contexts/keys/tables/caches, scratch and overlaps, aliases, exception/cancellation paths, destructor and last-alias retirement. Include startup, import and control costs. The **benchmark launcher owns subprocess funding before spawn**, covering startup/import/control, and retains it **until confirmed exit**; a child cannot retroactively fund its own startup. Reuse or extend shared source/attempt, reservation, transport and lifetime contracts without treating their existence as HE coverage. Separate reservation permission alone admits no primitive attempt.

**Remaining gates and workflow.** Full source parameters and ordered Q/P, exact complex-refresh behavior and restored capacity, joint numerical error, complete key/security and input/weight privacy contracts, admission/custody proofs and whole-model gates remain binding. Primitive qualification is separately reviewed and resource-admitted; no full-model or paper-runtime execution follows from this decision. Approved build work uses standard **uv/Maturin/Cargo** commands and normal options/tests, not bespoke wrappers, vendored/copied source or evidence archives. This update is documentation only; source findings and Poulpy history remain unchanged.

#### Generated Qwen residual refresh: source-only pre-spawn quote

**Cost shape only; known security rejection.** Price one full-packed `N=8192` domain (4096 complex slots, two copies of the 64-feature × 8-diagonal × 4-row tile), 64-bit native limbs, `FIXEDMANUAL`, uniform ternary secret, HYBRID with three large digits. Assume 25 Q primes (first 48 bits, then 24 × 40) and seven 60-bit P primes: the largest nine-prime digit is nominally 368 bits; six auxiliary primes are insufficient under the [HYBRID sizing rule](https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/schemerns/rns-cryptoparameters.cpp#L89-L155). Q alone is nominally 1008 bits. The [128-bit classical ternary limit is 218 bits](https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/core/lib/lattice/stdlatticeparms.cpp#L177-L179); the [parameter check includes P](https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/scheme/ckksrns/ckksrns-parametergeneration.cpp#L129-L156). This domain fails that check. A larger ring or different packing needs its own security check and quote.

**Input and depth.** One CtS-first bootstrap, budgets `(3,3)`, automatic baby/giant dimensions `(0,0)`. Depth 24 budgets 8 for the degree-104 polynomial, 6 double angles, 3+3 transform levels and 4 nominal levels after bootstrap. The [depth helper excludes scalar adjustments](https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/scheme/ckksrns/ckksrns-fhe.cpp#L2838-L2858). Start the generated graph natively at 16 Q towers; 14 drops leave two at residual scale `2^40`, noise-scale degree one. [`AdjustCiphertext` before `ModRaise`](https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/scheme/ckksrns/ckksrns-fhe.cpp#L857-L868) [consumes one tower](https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/scheme/ckksrns/ckksrns-fhe.cpp#L2894-L2905). This is an entry assumption, not an import of the depleted SEAL ciphertext. Usable restored depth would require an encrypted square and independent error checks on prefill/decode, including padding.

| Simultaneously retained evaluator coefficients | Conditional payload |
| --- | ---: |
| [Collapsed FFT](https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/scheme/ckksrns/ckksrns-utils.cpp#L707-L740): four layers per stage, `g=16`, `b=2`. The [rotation union](https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/scheme/ckksrns/ckksrns-fhe.cpp#L1917-L2054) is `j × 16^s mod 4096` for `j=1..16`, `s=0..2`: 48 entries minus overlaps 16 and 256 and identity = 45. Correction `−4095 ≡ 1` and graph strides 4, 32, 256 add none. Add conjugation (index 16383) and one relinearization key. Each [HYBRID key](https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/keyswitch/keyswitch-hybrid.cpp#L58-L133) has A/B vectors on QP. | 47 × 2 × 3 × (25+7) × 64 KiB = **564 MiB** |
| Transform tables: [setup](https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/scheme/ckksrns/ckksrns-fhe.cpp#L300-L315) gives `lEnc=21`, `lDec=5`; [CtS](https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/scheme/ckksrns/ckksrns-fhe.cpp#L2188-L2273) and [StC](https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/scheme/ckksrns/ckksrns-fhe.cpp#L2362-L2439) retain 31 plaintexts per stage on the respective Q prefix plus P. | 31 × (24+23+22 + 8+7+6 + 6×7) × 64 KiB = **255.75 MiB** |

One polynomial per prime costs `8192 × 8 B = 64 KiB`; **819.75 MiB is a coefficient floor**, not peak RSS or a reservation. No complete bound covers client key generation and evaluator import overlap, serialization buffers, resident K/V and anchor, raised copies, hoisted rotations, polynomial scratch, context/CRT caches, allocator capacity, mappings, or thread stacks. Exception, cancellation and last-alias retirement are unproved. **Refuse before spawn** unless the launcher can bind a security-valid exact ordered Q/P profile, ABI, layout and thread count to checked per-role phase bounds, reserve the simultaneous whole-HE peak under §1.3, and retain funding through confirmed exit and parent-buffer retirement. Unknown owners or failed checks return `Unsupported`; neither this floor nor sampled RSS admits a run.

**Minimum ring under the standard-table check.** For this same nominal prime budget, the parameter generator uses `QBound = 48 + 24×40 + 1 = 1009` and seven 60-bit auxiliary primes, for 1429 bits total. The [pinned ternary table](https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/core/lib/lattice/stdlatticeparms.cpp#L183-L189) gives 881 bits for `N=32768` and 1747 for `N=65536`, so `N=65536` is the first listed ring that passes this check. The sparse layout repeats a 4096-slot group eight times in one ciphertext. With automatic transform dimensions, [sparse rotation planning](https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/scheme/ckksrns/ckksrns-fhe.cpp#L1917-L2054) needs 46 distinct transform rotations plus three new folds, one correction, conjugation and relinearization. At 0.5 MiB per polynomial per prime, one 52-key map costs `52×2×3×32×0.5 = 4992 MiB`. Sparse CtS/StC each pack real and imaginary coefficients into the same transform plaintexts, so the table count stays unchanged and costs 2046 MiB. One key map plus tables is 7038 MiB; two simultaneous maps alone cost 9984 MiB, above an 8 GiB ceiling even before the evaluator tables or scratch. This rules out that overlapping two-map import on this budget; it does not establish what a streamed import would require.

**Smaller key-map candidate.** Explicit baby/giant dimensions `(4,4)` keep the same ring and depth. The [collapsed FFT parameter rule](https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/scheme/ckksrns/ckksrns-utils.cpp#L707-L740) and [giant-step evaluation](https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/scheme/ckksrns/ckksrns-fhe.cpp#L2623-L2652) trade one for seven serial giant-step rotations per stage. The rotation union needs 12 transform strides, four folds and one correction; graph strides are covered. Conjugation and relinearization bring it to 19 keys, or 1824 MiB per map. Two maps plus tables have a 5694 MiB coefficient floor. This is a candidate for tighter resource pricing, without a bound on total lifetime, measured accuracy, or security qualification.

#### Smaller OpenFHE candidate: two HYBRID digits and staged key transfer

For the **real-valued generated Qwen residual** in
[`qwen_ckks_projected_attention.py`](../../examples/benchmarks/qwen_ckks_projected_attention.py),
keep the 4096-slot layout, `N=65536`, depth 24, `FIXEDMANUAL`, budgets `(3,3)`,
dimensions `(4,4)` and the pinned default partial-sum radix `4`. Change only
the HYBRID digit count to two. [The parameter generator's estimate](
https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/schemerns/rns-cryptoparameters.cpp#L433-L505)
partitions the 25 Q towers as `13+12`. The largest digit estimates
`48 + 12×40 + 1 = 529` bits, so nine 60-bit P towers leave 11 bits against
the four-bit sizing margin. The nominal generator check is `1009 + 540 =
1549 ≤ 1747` for the pinned 128-bit classical ternary table. One digit
would give `1009 + 17×60 = 2029` and fail at this ring. This is a
source-level parameter check; the actual ordered primes and roots must
still be pinned and verified.

| HYBRID digits | P towers | 19 evaluation keys (MiB) | Evaluator transform tables (MiB) | One map + tables (MiB) | Two maps + tables (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 7 | 1824 | 2046 | 3870 | 5694 |
| 2 | 9 | 1292 | 2232 | 3524 | 4816 |

Each key has `2 × digits × (25+P)` polynomials at 0.5 MiB per polynomial.
The tables hold `31 × (24+23+22 + 8+7+6 + 6×P)` polynomials.
These are coefficient payloads. The two-digit profile saves 346 MiB
of retained evaluator coefficients against the matched three-digit profile;
changing digits also changes key-switch noise and work.

**Key-transfer design.** Client setup can call
[`EvalBootstrapSetup(..., precompute=false)`](
https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/scheme/ckksrns/ckksrns-fhe.cpp#L213-L245)
to populate the rotation plan without constructing transform plaintexts.
Make the setup process part of the client trust boundary, stage only the
evaluation keys, and let the launcher confirm its exit before creating the
evaluator. Keep the client decryption key client-side and include the
remaining client process and staging buffers in the reservation. Stage one
key at a time; 1292 MiB is the cumulative coefficient payload of all staged
keys, 68 MiB per key. Import into one preconfigured evaluator context.
[Key-map insertion](
https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/cryptocontext.cpp#L354-L382)
holds shared pointers to the key objects; inserting a reference does not
duplicate the coefficient payload. Complete import before evaluator
`EvalBootstrapPrecompute` and keep the map for the encrypted evaluation.

The stock [subset deserializer](
https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/include/cryptocontext.h#L946-L975)
loads the entire supplied archive before selecting indices, and its
[coefficient-vector decoder](
https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/core/include/math/hal/intnat/mubintvecnat.h#L834-L845)
resizes from an archive field. A key-count or byte-length limit outside
that decoder does not bound its allocations. A candidate PLLM ingress
would bind authenticated key roles/indices and exact ordered Q/P to the
request, read fixed-size evaluation-form coefficients into locally shaped
polynomials, and move the A/B vectors into [`EvalKeyRelinImpl`](
https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/include/key/evalkeyrelin.h#L124-L171).
The wrapper must reject duplicates, omissions, and noncanonical coefficients,
and retire a partially imported evaluator without returning a result.

 **Qualification order.** Establish a whole-lifetime
quote: count setup, context/NTT caches, packed inputs and padding,
key-switch/rotation scratch, and bootstrap polynomial temporaries under a
fixed single-thread build, then check full reservation through child exit.
If admitted, require a strictly increased usable tower budget. Square and
rescale while preserving one further usable multiplication level, a
continuation the depleted two-tower input cannot support. Check all
prefill/decode slots against the independent residual-squared oracle with
only terminal client decryption.

**Prototype evidence (local Apple Silicon).** The
[standalone Rust probe](../../benchmarks/native/openfhe_refresh/README.md)
built with pinned OpenFHE and checked the small HYBRID key codec against
original-key arithmetic: identical rotate/square ciphertext coefficients,
level and scale; all eight terminal slots within `2.63×10⁻⁷` of the independent
oracle; short, trailing, and noncanonical records refused. The separate
public context probe returned 25 Q and nine P limbs with a 1549-bit actual
QP product under the 1747-bit table limit. Its ordered-basis CSV (header
included) has SHA-256
`001b481d938c23c6c3669ca7a603acb90ff9193f4fd4c5bd31513cb32bbe9e97`.
Public context generation peaked at 75.7 MiB RSS. The `refresh-plan` mode
also ran the pinned bootstrap planner with `precompute=false`: all 18
automorphism indices matched the independent rotation schedule, and both
evaluation-key registries stayed empty. Including one relinearization
key, the key payload is 1292 MiB. The evaluator context also retains four
ring-sized NTT arrays and two 16-word inverse arrays per limb (68.01 MiB).
One map, transform tables and NTT arrays therefore have a 3592.01 MiB
coefficient floor. The public planning command peaked at 76.6 MiB RSS; it
 includes the NTT arrays but excludes keys, transform tables, encrypted
 operators and refresh. These numbers do not bound whole-process peak.

 **Public setup measurement.** The `refresh-public-setup` command built the
 actual CtS and StC tables for the same profile with both evaluation-key
 registries empty. The public retained-array floor includes 23.25 MiB of
 packed complex values in 186 transform plaintexts and 3.125 MiB in the
 complex FFT cache, in addition to the table coefficients and NTT arrays:
 2326.38 MiB in total. With one full key map, the corresponding retained
 floor is 3618.38 MiB. On the Apple Silicon host, two isolated probe processes
 peaked at 2354.13 and 2353.19 MiB RSS and took 2.04 and 1.72 seconds
 respectively (`/usr/bin/time -l`). System Swapouts did not increase in
 either measurement. This observes table construction and retirement
 without keys.

 **Client key generation.** The stock
 [bootstrap key generator](
 https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/scheme/ckksrns/ckksrns-fhe.cpp#L359-L395)
 keeps the entire automorphism map alive until it returns. Staging its output
 record by record therefore does not bound client generation to one key.
 The [single-index generator](
 https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/schemebase/base-leveledshe.cpp#L336-L379)
 uses the same permutation and HYBRID switch for a one-element index list;
 the conjugation path uses the same `M-1` permutation, which is its own
 inverse. Generate, stream, then drop each key without registering the
 client map. For one rotation, the named polynomial buffers comprise the
 client key pair (three Q polynomials), permuted secret (one Q), one output
 key (four QP) and the [extended secret and current Gaussian error](
 https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/keyswitch/keyswitch-hybrid.cpp#L58-L134)
 (two QP), totaling `4×12.5 + 6×17 = 152 MiB` before limb temporaries,
 context, writer buffers and process overhead. Evaluator ingress can fill
 one complete key in place with the 4 KiB coefficient codec; no packed
 68 MiB input buffer is needed if the caller gives it a bounded record
 stream. The small ingress control exercised the one-index path and matched
 all eight complex conjugate slots as well as the rotate/square oracle.
 `refresh-keygen-setup` generated all 19 keys for the pinned Qwen profile,
 wrote one key at a time to `/dev/null`, and kept both registries empty.
 It took 2.57 seconds, peaked at 231.17 MiB RSS and did not increase system
 Swapouts. No table construction, evaluator import or refresh ran.

 **Combined evaluator setup measurement.** In the
 [two-process pipe control](../../benchmarks/native/openfhe_refresh/README.md),
 the client generated and streamed the same 19 records (1,354,760,192
 coefficient bytes). The evaluator built the tables and decoded and retained
 all 19 keys until EOF, with no secret key or registry publication. The
 evaluator peak was 3640.00 MiB RSS and the client peak was 232.09 MiB RSS
 (3.78 GiB summed separate maxima); elapsed time was 4.29 seconds for the
 evaluator and 4.25 seconds for the client. System Swapouts did not
 increase. An empty stream failed with a short-record refusal and no
 success output. This measures only setup with a trusted local pipe and
 fixed record order; the complete peak bound for live ciphertexts,
 arithmetic scratch, reservations and retirement is still open.

 **Accuracy screen and revised candidate.** The 40-bit `FIXEDMANUAL`
 profile is now a setup baseline. At reduced ring degree 4096 and 256 real
 slots, it restored towers but the refreshed square failed terminal
 decryption. The control
 is too small to qualify security or Qwen-size accuracy. A separate
 `FLEXIBLEAUTO` arm with a 58-bit first modulus, 57-bit scale moduli, and
 five HYBRID digits passed six fresh reduced-ring runs. Each run started with
 two towers, kept four after an encrypted square and rescale, and matched all
 256 terminal slots (including 32 zeros) with maximum observed absolute
 error `2.17×10⁻⁶` against the `5×10⁻⁵` target. The control decrypted only the
 terminal square in the passing arm.

 At Qwen size (65536 ring degree, 4096 sparse slots), the precision profile
 passed OpenFHE's 128-bit classical parameter check: 25 Q plus five P
 limbs, 1726 actual QP bits against a 1747-bit limit. Both profiles planned
 the same 18 automorphism indices plus one relinearization key. The
 precision profile has 150 MiB per key and 2850 MiB of cumulative key
 coefficients; the retained-array estimate including transforms and caches
 is 4796.38 MiB. In the two-process setup measurement with `--precision`,
 the evaluator peaked at 4822.34 MiB RSS and the client at 318.73 MiB RSS
 (5.02 GiB summed separate maxima). Elapsed time was 6.34 and 6.27 seconds,
 respectively, with no increase in system Swapouts. This measures setup.

 **Two-process conformance candidate.** The separate client and evaluator
 exercised the same bounded key ingress on a reduced ring. The evaluator
 received only evaluation keys and ciphertexts. It added the two inputs,
 refreshed and squared them, and returned two rescaled four-tower
 ciphertexts. The client decrypted only those terminal outputs. Across
 512 slots including padding, maximum error against the squared sum was
 `1.83×10⁻⁶` in the recorded run. The full-size arm uses the same logical
 packing and independent Qwen oracle as the shallow residual experiment,
 with an additional square in the oracle. Its execution guard sets hard
 Linux address-space caps of 1 GiB for the client and 7 GiB for the
 evaluator, with separate host/cgroup headroom checks and a swapout check
 through retirement. These caps bound the roles, including allocator
 retention; they do not establish that full-size refresh fits.

  The local Linux VM reported 7.75 GiB total and 3.26 GiB available against
  the 9 GiB launch floor. The runner refused before starting either role.
  Qwen-size consumption under hard caps remains unmeasured.

  **Native macOS run.** The full-size generated Qwen oracle also runs
  directly on macOS. The driver uses the shared Mach availability, pressure
  and swap readings, with a 9 GiB launch floor and a 1 GiB ongoing floor.
  It samples aggregate driver plus client/evaluator RSS every 50 ms, and
  rejects readings above 8 GiB or any swap growth. This is an observed
  resource limit; it cannot bound growth between samples. On the same
  57-bit parameter profile, a single bootstrap completed at full size with
  client-only terminal decryption, but the squared residual missed
  `5×10⁻⁵` (observed absolute error `2.63×10⁻⁴`).

  OpenFHE's two-iteration correction (six correction bits) reuses the same
  parameters and evaluation keys. The evaluator bootstraps the encrypted
  error without client feedback. Two-tower inputs yield a three-tower
  ciphertext after the square and rescale; the client decrypts the final
  result. On Apple M5 (macOS 27.2.1), three fresh-key runs each matched all
  4096 prefill and 4096 decode slots, including padding, to the
  [shared oracle](../../examples/benchmarks/qwen_ckks_backend_residual.py).
  Maximum absolute error was `3.15×10⁻⁶` in prefill and `2.87×10⁻⁶` in
  decode. Sampled aggregate RSS peaked at 5.55 GiB across runs, with zero
  swap growth. Each local command took 44.67–46.13 seconds including key
  generation, setup, both phases and retirement. The generated fixture
  supplies a clear-reference projection as input to client encryption.
  This qualifies the real-slot refresh slice; encrypted attention, trained
  execution and scheme conversion are outside its scope.

  The projected-refresh arm moves the generated Qwen O tile inside that
  evaluator session. It encrypts context and residual separately, applies
  the shared masked two-diagonal projection with the existing step-32 key,
  and drops from three towers to the two-tower residual level. No
  intermediate plaintext crosses the role boundary. The generated context
  fixture has nonzero unused lanes so the all-slot oracle also verifies
  output masking. Two fresh-key native macOS runs each checked all 8,192
  slots; worst absolute error was `3.23e-6` against `5e-5`. Evaluator
  setup took 6.37–6.61 s, prefill arithmetic 19.78–20.19 s, and decode
  arithmetic 19.90–20.05 s. Peak sampled aggregate RSS was 5.56 GiB
  with zero swap or swapout growth. The existing six SEAL
  projection/residual comparison arms also passed after sharing the mask
  and diagonal definition.

  The `openfhe-attention-refresh` arm starts with encrypted packed Q, K
  and V and runs the shared THOR-style real-slot attention and masked O
  recipe for one generated Qwen2 head. Each phase has 117 public operations
  and at most 16 live graph ciphertexts, excluding backend scratch. The
  schedule consumes 14 levels from its 16-tower input, reaching the
  two-tower residual and refresh boundary. Rotations 4, 32 and 256 reuse
  the bootstrap keys. The evaluator checks each operation's level and
  scale, including `FLEXIBLEAUTO` alignment for mixed-level arithmetic.
  Only the client decrypts the final squared and rescaled result. Decode
  re-sends the packed prefix; the experiment does not qualify encrypted
  KV residency, trained Qwen, or other attention recipes.
  Three fresh-key native macOS runs each checked 4,096 prefill slots and
  4,096 decode slots, including padding. Worst absolute error was `2.82e-6`
  against `5e-5`; after the square and rescale, three towers remained.
  Evaluator setup took 6.31–6.66 s, prefill arithmetic 22.38–22.97 s, and
  decode arithmetic 22.25–22.89 s. Total local runtime was 51.83–52.97 s,
  with 5.54 GiB peak sampled aggregate RSS and zero swap or swapout growth.

  The NEXUS repeated-squaring recipe also ran through the same refresh
  session and slot oracle (`--backend openfhe-nexus-refresh`). Each phase
  recorded 81 packed operations and six live plan ciphertexts at peak,
  versus 117 operations and 16 live ciphertexts for the THOR recipe. Both
  enter refresh with two towers and retain three after the square and
  rescale. Across three fresh-key native runs the NEXUS arm checked all
  8,192 slots per run, with `3.16e-6` worst absolute error against `5e-5`,
  49.27–50.59 s total local runtime, 5.54 GiB peak sampled aggregate RSS,
  and zero swap or swapout growth. Timings are from separate local runs,
  rather than interleaved trials.

  The CacheMir-style arm (`--backend openfhe-resident-refresh`) retains
  encrypted K/V and the encrypted centering anchor on the evaluator across
  prefill refresh. Decode merges a single new logical row into that state;
  it does not resend the four prefill rows. The same polynomial attention,
  projection, residual, refresh, and square/rescale recipe checks all 8,192
  slots with client-only terminal decryption. Three fresh-key native runs
  had worst oracle error `3.001e-6` against `5e-5`, took 52.55–53.41 s,
  and peaked at 5.62 GiB sampled aggregate RSS with zero swap or swapout
  growth. This is a single append on generated prepacked Q/K/V.

  A sequential fresh-key comparison (`--compare-full-prefix`) used the same
  polynomial recipe and dense oracle in both arms. Resident K/V and full
  prefix resend differed by at most `3.09e-6` in prefill and `3.70e-6` in
  decode, across all 4,096 slots per phase. Sampled aggregate RSS peaked at
  5.59 GiB for resident K/V and 5.51 GiB for full-prefix resend, with zero
  swap or swapout growth in both arms.

  Fixed-size frames make the decode ciphertext upload 52,428,832 bytes
  whether it carries the new row or the full prefix. Resident prefill
  uploads 69,206,056 bytes, including an extra encrypted anchor of 16,777,224
  bytes. Each phase downloads 3,145,736 ciphertext bytes. These are local
  operator frames excluding evaluation keys and public plans, with no WAN
  timing inference.

  A matched generated 4+2 run (`--two-decodes --compare-full-prefix`)
  checked all 12,288 slots per arm. The resident/full-prefix difference
  was at most `3.81e-6` overall and `2.33e-6` on the second decode.
  Zeroing the first appended K/V row changed second-decode output by
  `0.0358`, against a `5e-5` tolerance. All three fresh-key arms peaked
  below 5.59 GiB sampled aggregate RSS without swap or swapout growth.
  Each resident decode still uploaded 52,428,832 ciphertext bytes.

  The native `--checkpoint` probe staged layer-0 tensors from local
  Qwen2.5-0.5B-Instruct revision `7ae557604adf67be50417f59c2c2f167def9a775`.
  Staging quoted 2.31 GiB launch availability (988,097,824-byte source
  file, 128 MiB staging allowance, 25% margin, and 1 GiB host reserve).
  The same 4+2 CKKS profile quoted 8.51 GiB separately (6 GiB role-tree
  basis, 4,428,192 bytes of plan and fixture allowances, the same margin
  and reserve). The probes retain the sampled 8 GiB aggregate RSS cap,
  normal-pressure and zero-swap-growth requirements. These are scoped
  estimates for the standalone probe.

  One native checkpoint-backed 4+2 run checked all 12,288 slots within
  `5e-5`; worst absolute error was `3.09e-7`. End-to-end time was 76.39 s;
  the role tree peaked at 5.52 GiB sampled RSS with zero swap or swapout
  growth. The fixture uses one trained Q/K/V head, float32 RMSNorm and
  RoPE, two trained O diagonals, and predetermined input tokens. Reciprocal
  feature scaling on the client preserves centered scores and keeps packed
  operands in the existing numeric bounds. This single-head schedule covers
  neither dense O nor grouped-query attention.

  The separate `examples.benchmarks.qwen_ckks_attention_block` probe uses
  the same layer-0 checkpoint and 4+2 workload. It shares the packed causal
  attention recipe and sends K/V once per KV group per phase, with a single
  new row per group on decode. A fixed-degree polynomial covers stabilized
  scores in `[-20, 0]`. The client computes the row maxima and encrypts the
  shifts; this requires client access to the Q/K fixture but reveals no
  maxima to the evaluator. An independent oracle uses exact causal softmax
  and the full dense O matrix.

  The dense projection traverses the 14 input heads and streams fixed-size
  diagonal products into seven 128-channel output tiles. Baby-step/giant-step
  rotation reuses 32- and 256-slot keys from the bootstrap map. Each attention
  plan stays below the 128-record limit; the separate projection is bounded
  by the admitted head/tile count and exactly 64 diagonals per input head
  and tile. Plans, rotation availability, and projection coefficients are
  checked before the client generates keys. After residual addition and
  refresh, each tile produces the signed attention residual and its
  square/rescale continuation. The client opens both only after the
  evaluator has finished all three phases. Inputs are preplanned;
  this path does not include encrypted Q/K/V projection or RMSNorm,
  an MLP, or autoregressive generation.

  One native full-block run matched 86,016 signed slots and 86,016
  square-control slots, including padding. Worst absolute errors were
  `5.43e-6` and `2.43e-6` respectively, against `5e-5`. Three modulus
  towers remained after square/rescale. The run took 633.29 s end to end;
  evaluator phase times were 208.17, 205.53, and 211.59 s. Peak sampled
  aggregate RSS was 5.53 GiB with zero swap or swapout growth; the launch
  quote was 8.91 GiB including the 1 GiB host reserve. Operator ciphertexts
  uploaded 544 MiB at prefill and 512 MiB per decode, and downloaded 49 MiB
  per phase for both outputs. These are local measurements excluding
  evaluation-key and plan bytes from the operator counts.

  The evaluator-centered comparison keeps the checkpoint, dense O, and
  resident K/V schedule. It subtracts the active row mean on encrypted
  scores, then approximates a quarter-exponential over centered scores in
  `[-9, 13]`. Two normalized squares and a final reciprocal yield the
  attention weights. Public denominator intervals and a scaled Chebyshev
  reciprocal bound the approximation without an encrypted comparison or
  intermediate refresh. The fixture checks the score interval independently;
  the evaluator accepts encrypted Q/K/V without consuming fixture-derived
  shifts, anchors, or feature gains. This profile uses 25 Q/K towers and
  six V towers on the same context and key profile.

  The 128-channel two-head control passed all 24,576 terminal slots with
  worst signed error `4.71e-6` and squared error `1.33e-7`. It ran in
  117.97 seconds locally, sampled 5.26 GiB aggregate RSS, and recorded
  zero swap growth. Centering must leave inactive lanes at zero before
  the polynomial powers: zeroing only the coefficients for those lanes
  does not prevent their powers from amplifying CKKS noise.

  The full evaluator-centered run passed all 172,032 terminal slots across
  14 query heads, two resident K/V heads, and the dense 896×896 O projection.
  Worst signed and square/rescale errors were `6.11e-6` and `1.52e-6`
  against `5e-5`. It took 747.93 s locally, 18.1% longer than the
  client-shift run; evaluator phases took 244.18, 246.26, and 249.59 s.
  Peak sampled aggregate RSS rose from 5.53 to 5.77 GiB, with zero swap
  or swapout growth. Operator ciphertext upload fell to 426 MiB per phase
  (21.7% less at prefill and 16.8% less per decode). Download stayed at
  49 MiB per phase. Only the client decrypts terminal outputs; Q/K/V and
  RoPE still enter as client-staged tensors for fixed tokens.

  The [input RMSNorm probe](../../examples/benchmarks/qwen_ckks_rms_norm.py)
  starts from encrypted embeddings for the same six checkpoint tokens.
  It sums each width-896 row in a 1024-feature padded layout, adds the
  checkpoint epsilon, and evaluates a degree-12 inverse RMS polynomial
  using a fixed public energy interval and public gamma. The evaluator
  neither receives nor opens row energy. RMSNorm uses nine levels
  (11 towers in, two out). Refresh restores four towers, and a square
  and rescale leaves three. Only the client opens the refreshed row and
  its square. All 24,576 slots including padding met `5e-5` across
  prefill and two decodes; worst signed and squared errors were `5.15e-6`
  and `3.19e-6` against float64 RMSNorm on widened BF16 weights. The local
  run took 68.48 s and sampled 5.56 GiB aggregate peak RSS with zero swap
  growth. A prior attempt stopped at the swap-growth guard.

  The [dense QKV/RoPE probe](../../examples/benchmarks/qwen_ckks_qkv.py)
  extends encrypted RMSNorm through all 14 query heads and two K/V heads
  with the same checkpoint and tokens. It interleaves four token lanes
  across 1,024 feature positions, packs Q in one tile and K/V in another,
  and uses the shared baby-step/giant-step projection. Folding the public
  position-dependent RoPE into the Q/K weights and biases keeps the
  projection and RoPE at one level. There is no refresh or intermediate
  opening: 12 input towers become two at the terminal QKV tiles.
  The client checked all 24,576 slots, including padding, against
  independent dense float64 projection followed by RoPE. Two fresh-key
  runs had worst error `1.01e-6` against `5e-5`, took 27.03–27.29 s, and
  sampled up to 2.10 GiB aggregate RSS with zero swap growth. Ciphertext
  upload was 12 MiB and download 4 MiB per phase, excluding keys and the
  97.59 MiB public plan across all three phases. This tests QKV/RoPE
  separately from attention; no encrypted repacking or K/V append into
  the attention schedule is exercised.

  The fixture independently checks the public energy interval; arbitrary
  prompts and BF16 activation rounding remain outside this result.
  Refreshing the RMSNorm output restores enough depth for a projection,
  but the qualified evaluator-centered attention path alone needs 25
  Q/K towers. With one level for dense QKV, the unfused chain needs at least
  35 input towers before any layout costs. A 35-tower Q chain alone exceeds
  the current ring's 1747-bit security limit at the qualified 57-bit scale.
  A no-key OpenFHE parameter check confirmed that `N=65536` refuses
  this depth and `N=131072` admits 35 Q and 18 P towers (3077 QP bits,
  two HYBRID digits). Keeping the same `(3,3)` bootstrap budget and `(4,4)`
  transform split at the larger ring would need 20 rotation keys and
  one relinearization key. Their coefficients alone total 4452 MiB;
  resident bootstrap transform coefficients add 7998 MiB, for a floor
  of 12,450 MiB before scratch. This rules out a direct expansion of
  the resident refresh profile under the 8 GiB cap.

  A separate public-parameter check omitted bootstrapping at `N=131072`
  (`FLEXIBLEAUTO`, 60-bit first modulus, 57-bit scaling, two HYBRID
  digits, `HEStd_128_classic`). A 36-tower chain, which budgets one
  additional level for layout conversion, passed with 18 P towers
  (3,136 QP bits). Each full-basis evaluation key has 216 MiB of
  coefficients. Forty Q towers also passed (3,484 QP bits); 44 were
  refused.

  The [composed attention probe](../../examples/benchmarks/qwen_ckks_attention_block.py)
  uses the 36-tower profile without bootstrap tables. Nine levels
  perform RMSNorm, one projects dense QKV with folded RoPE, and one
  repacks the interleaved heads into the admitted 25-tower Q/K
  attention layout (V is downswitched to six towers). The evaluator
  builds and retains encrypted K/V, derives its own score
  stabilization, and returns only the signed dense O plus residual
  at two towers. The client sends embeddings and separately packed
  encrypted residual tiles; no plaintext QKV or intermediate
  ciphertext is needed from it. The same two non-bootstrapping
  roles stream ten rotation keys and one relinearization key. The
  key coefficient subtotal is 2,376 MiB. Admission adds room for the
  roles and scratch, live ciphertext and fixture/plan copies, a 25%
  margin and 1 GiB host reserve, with the same sampled 8 GiB RSS cap.

  The checkpoint-backed two-head control kept the full embedding
  width and used a 128×128 O submatrix. It matched all 12,288 terminal
  slots, including padding, across prefill and two resident decode
  steps. Worst error was `8.90e-8` against `5e-5`. The native run took
  629.74 s and sampled 5.29 GiB aggregate peak RSS against a 6.49 GiB
  estimate, with zero swap or swapout growth. Operator upload was
  76 MiB and download 4 MiB per phase, excluding keys and public plans.
  This is a fixed-token attention control without an MLP or token
  generation.

  The full checkpoint-backed run used 14 query heads, two resident K/V
  heads, and the dense 896×896 O projection. All 86,016 terminal slots
  across four prefill tokens and two decode steps, including padding,
  matched the independent exact-softmax and dense-projection oracle
  within `5e-5`; worst error was `3.63e-7`. The client alone decrypted
  the terminal residuals. The native macOS run took 1,636.21 s locally
  and sampled 5.24 GiB aggregate peak RSS against a 6.67 GiB estimate
  (7.67 GiB launch requirement including host reserve), with zero swap
  or swapout growth.

  Operator ciphertext upload was 100 MiB and signed-output download
  was 28 MiB per phase, excluding keys and 105.13 MiB of public plan
  across the request. Upload fell 76.5% from the 426 MiB in the
  evaluator-centered client-staged run; local elapsed time was 2.19×
  higher. The runs differ in ring size, where RMSNorm and QKV execute,
  and whether the output is refreshed and squared. This qualifies
  fixed-token layer-0 attention with encrypted inputs; the two-tower
  residual still needs a continuation profile to feed encrypted
  post-attention RMSNorm and MLP.

  **Leveled continuation control.** The no-key
  OpenFHE probe admitted both `N=131072` profiles with 4,096 slots and two
  HYBRID digits: 53 Q and 20 P limbs at 43-bit scale (`QP=3497` bits), and
  54 Q and 20 P at 42-bit scale (`QP=3487` bits), against a 3,523-bit
  128-bit classical parameter limit. Neither quote generated keys or
  bootstrap tables.

  Start at 53 towers: input RMSNorm (9), QKV/RoPE (1), Q/K repack (1),
  attention (22), dense O (1), post-attention RMSNorm (9), parallel
  gate/up (1), SiLU (5), gate/up product (1), and down (1) consume 51
  towers. The final addition joins the residual at two towers. The O
  output already packs 128 features at stride 32, so the MLP needs no
  layout rescale. SiLU evaluates on `gate/3`, produces `SiLU(gate)/2`,
  and folds the factor of two into down weights. A clear slot-rounding
  screen gave inverse-RMS and SiLU errors of `3.79e-7` and `5.62e-7` or
  less at both scales. Prefer the higher-precision 43-bit scale for
  this exact depth; the 42-bit profile leaves one additional tower.
  Neither screen represents FFT, key-switch, scale-alignment, or trained
  propagation error.

  The control uses eight resident rotation keys (`-32, 1, 4, 32, 64,
  256, 512, 2048`) and one relinearization key. Lower logical rotations
  `16` and `1024` to four applications of `4` and two of `512`,
  respectively, in the evaluator so the 136-operation attention wire
  plan stays unchanged in size. Include repack keys `-32`, `1`, and
  `2048`; MLP BSGS reuses `32` and `256`. Client streams one 292 MiB key
  at a time; evaluator retains a single 2,628 MiB map. No bootstrapping
  tables. The quote charges both public contexts (640 MiB from no-key
  peaks rounded up), driver overhead, and two copies of the 101.19 MiB
  encoded public plan plus fixture buffers. The import phase charges
  one in-flight client key (292 MiB) and 512 MiB for key generation,
  ordinary keys, and scratch, overlapping the evaluator's full key map
  and staged tables. During evaluation, it charges both native
  roles at one client thread and up to four evaluator threads: 1,586 MiB
  of live ciphertext coefficients, 292 MiB for HYBRID digits and
  accumulators, 416 MiB allowance for concurrent evaluator alignment,
  encoding and thread scratch, and 320 MiB for overlapping client
  encryption and its secret key. The client releases its public key
  before streaming and generates no evaluation keys after ingress starts.
  The evaluator releases per-phase plans at last use, retires resident
  KV after the final decode and clears the key registry before reply.
  With the existing 25% margin the 43-bit estimate is 7.59 GiB, plus the
  unchanged 1 GiB host reserve. This is a sizing estimate; phase RSS
  high-water marks and sampled aggregate role-tree RSS still need native
  measurement. Existing pressure, headroom, zero-swap and 8 GiB sampled
  aggregate RSS gates apply.

  Use local BF16 Qwen2.5-0.5B-Instruct revision
  `7ae557604adf67be50417f59c2c2f167def9a775`, layer 0, full 896-channel
  input embeddings, first two query heads and first K/V head (width
  64), the leading 128×128 O weight submatrix, first 128 post-attention
  RMSNorm weights, and leading 128×128 gate/up/down submatrices
  (trained intermediate width 4,864). Four prefill tokens followed by
  two single-token resident decodes use tokens `9707, 11, 1495, 0,
  198, 785`. Before roles start, verify scaled RMS energies and gate
  ranges against the public polynomial envelopes and check an
  independent float64 softmax/SwiGLU oracle. Only client decrypts the
  three terminal tiles; compare all 12,288 slots at `5e-5`, including
  padding. The 43-bit native path checks fixed wire shape and exact
  nominal scale at each wire level, validates the packed layout and
  basis after each packed operation, and hands the live 19-tower
  attention residual directly to the MLP. First run generated sparse
  weights with `python -m examples.benchmarks.openfhe_ckks_continuation
  --openfhe-probe PATH`, then add `--checkpoint LOCAL_SNAPSHOT` for the
  trained control. Generated weights use the same ring, depth, roles
  and packed layout, with sparse public projections to reduce work.
  `--quote-control 43` prints the checkpoint-free sizing estimate.
  Generated live parity passed below; checkpoint-backed continuation is unrun.

  The one-thread generated control used probe SHA-256
  `a460440164e7f2fbdfd1d6520a98e6cbbe24c9845d6e8852a9ffa612cf76ba3c`
  and `--evaluator-threads 1 --timeout 1800`. Both roles reported one
  requested thread, OpenFHE limit one, and observed startup team one.
  Eleven preflight samples showed normal pressure, 10,681,286,656–
  11,841,060,864 B available, and stable swap counters. After key
  import and before QKV readiness, Darwin pressure reached `warning`.
  Evaluator high-water marks were 426,295,296 B after plan staging and
  2,999,386,112 B after key import. The driver sampled peaks of
  4,958,519,296 B aggregate, 896,483,328 B client and 3,958,964,224 B
  evaluator. Minimum sampled available memory was 7,550,320,640 B;
  both swap-growth counters stayed at zero through retirement. Both
  roles were reaped at `-9`; two cleanup observations counted as sample
  or guard errors. No terminal plaintext or parity result was emitted.
  This is partial residency evidence for the existing all-key schedule.

  **Stage-local evaluation keys: small custody control and generated
  continuation passed.**
  The plan-staging high-water mark was 426 MB, versus 3.00 GB after
  importing keys and 3.96 GB sampled evaluator peak before QKV.
  Target key lifetime first. Each 43-bit evaluation key carries
  306,184,192 B of coefficients. The previous nine-key registry carries
  2,755,657,728 B. The stage-local evaluator residency per phase is:

  | Stage | Physical rotation steps | Relin | Coefficient bytes |
  | --- | --- | --- | ---: |
  | Input RMSNorm | 4, 32, 64, 256, 512, 2048 | yes | 2,143,289,344 |
  | Dense QKV | 4, 32 | no | 612,368,384 |
  | K/V and both Q repacks | -32, 1, 4, 2048 | no | 1,224,736,768 |
  | Both attention heads and O | 4, 32, 64, 256, 512 | yes | 1,837,105,152 |
  | Post RMSNorm and SwiGLU | 32, 64, 256, 512, 2048 | yes | 1,837,105,152 |

  The packed attention plan already realizes logical 16 as four
  rotations by 4 and logical 1024 as two by 512. Dense QKV stays at
  stride 4 even on decode. Repack uses plaintext products, so it
  needs no relin key. Repack both Qs before attention, keeping their
  original head and O accumulation order; holding the second 42-tower
  Q costs 84 MiB until used. This avoids reloading repack keys between
  heads. Drop keys before importing replacements: 584 MiB less in
  input norm, 2,044 MiB less during QKV, and at least 876 MiB less
  in each subsequent stage. These are coefficient deltas, not RSS
  predictions. The attention stage still owns the resident KV and
  Q operands. Measure allocator retention at each transition.

  The implementation reuses the bounded coefficient writer/reader and
  an evaluator-owned mode-0600, unlinked temporary file with bounded I/O
  buffers. The inherited pipe binds key index, epoch, QP geometry and
  coefficients with BLAKE2b-256; canonical coefficient reads verify the
  digest before installation. Spool once from the
  existing stream without constructing all nine OpenFHE objects;
  decode and validate each record before first use. Replay evaluation
  keys only and never spill or reload the client secret key. Between
  synchronous operators erase expired entries from the tagged map
  and clear relin when absent from the next stage. Keep only the
  intersection, with no copied key owners across transitions, and
  assert the exact registry before resuming. Write 2,755,657,728 B to
  scratch once; read 36 records (11,022,630,912 B), of which 27 are
  reloads (8,266,973,184 B). Pipe key traffic stays at nine records.
  These are logical bytes, not allocated blocks or independent kernel
  I/O. Budget about 3 GiB free for the uncompressed, sequential spool and
  filesystem overhead; physical allocation has not been measured. The
  host admission quote separately charges 64 MiB for cache. Darwin
  requires `F_NOCACHE` before copying payload; refusal closes the
  unlinked descriptor without a cached fallback.

  On commit `783d0cefcbb0dd1b2b5b546467882db403b881d3`, offline CMake
  3.31.10 / LLVM 23.1.7 and locked Rust 1.85.1 release builds took
  3.70 s and 1.31 s on arm64 macOS. The build used `cmake --build
  "$INGRESS_OMP" --parallel 1` against the existing configured OpenMP
  directory, then `cargo +1.85.1 build --offline --locked --release -j1
  --manifest-path benchmarks/native/openfhe_refresh/Cargo.toml` with a
  disposable `CARGO_TARGET_DIR`. `PLLM_OPENFHE_PROBE_LIBDIR` pointed to
  `INGRESS_OMP`, `PLLM_OPENFHE_LIBDIR` to the pinned `install-omp/lib`,
  and `PLLM_OPENFHE_OPENMP_LIBRARY` to
  `/opt/homebrew/opt/llvm/lib/libomp.dylib`. The one-thread native
  `ingress` control passed
  ten custody checks and three legacy malformed-record cases, exact
  ciphertext rotate/square and complex conjugation checks, and the
  eight-slot Rust oracle (maximum absolute error `2.674e-7`). The
  ten checks cover truncated and faulted input, duplicate and wrong
  index, bad digest, changed epoch, partial replacement failure,
  premature release, closed-spool replacement and final release.
  Weak owners expired, registries emptied, and the private scratch
  directory was empty and removed on exit. This was a same-process
  test; an injected late fault in a distinct evaluator role with
  assertion of no terminal reply remains open. Cache-bypass setup
  succeeded; its syscall failure branch was source-reviewed only.

  Ingress took 0.47 s and peaked at 75,186,176 B RSS. A complete small
  spool wrote 5,242,880 logical B; the final release case read
  5,242,880 verified record B with zero reloads. Darwin process-wide
  block operation counters reported 0 input and 0 output; they do not
  resolve spool I/O or allocation. Sampled available headroom stayed
  at or above 11,348,475,904 B with normal pressure and no swap-used
  or swapout growth. Probe SHA-256:
  `1e5116b02c082f057dadb6bce3bbf50c946391ba606f9b4a982609248f0a34b9`;
  standalone C++ archive SHA-256:
  `358aaa6773b43dd6fca3ba0d5bcfe4e09af518d971c5fdbccb8236575d9e58ae`.
  Linked OpenFHE archive and `libomp` hashes and the build/ingress
  measurements are in `target/openfhe-v1.6.1/continuation-custody-fault.log`.

  Second priority: retain whole-plan validation before admission but
  materialize only each phase's dense QKV table if sampled memory
  still warrants it. Future decode QKV tables alone total 33,685,504 B;
  prefill's own dense table is 67,174,400 B and cannot be removed by
  phasing. Keep packed-operator last-use retirement; the 671 live
  towers traced for input norm represent 1,342 MiB of ciphertext
  coefficients, so profile that stage before adding a new execution
  schedule. Neither change should relax validation or alter precision.

  Using the common peak ciphertext and scratch allowances in every
  stage and crediting only the live-key count, estimated aggregate
  process RSS is 6.87/5.09/5.80/6.52/6.52 GiB for RMSNorm/QKV/repack/
  attention-O/MLP respectively (25% margin included). Key streaming
  into the spool quotes 2.17 GiB process RSS with the same public
  payload allowance and margin. Allocator retention can erase the
  savings in sampled RSS after retirement; plan against 6.87 GiB
  across evaluation until measured and charge the 64 MiB cache
  separately. At the unchanged launch floor, that leaves 698,351,616 B
  beyond the estimate, cache and 1 GiB ongoing reserve; the last small
  control's minimum sample was 2,129,414,670 B above the launch floor
  and is not a fresh admission sample.

  **Generated live result (local, 2026-12-11).** Run from clean isolated
  PLLM `783d0cefcbb0dd1b2b5b546467882db403b881d3`, tree
  `9475b260ae053aa8df3b7d3759f6c98f53f30e3a`. The observed PLLM and
  benchmark imports resolved inside that checkout, with Python 3.13.15,
  NumPy 2.5.3 and psutil 7.2.2 supplied by the existing environment.
  Reuse the offline CMake/locked Rust release probe fingerprinted above,
  built against OpenFHE v1.6.1 `b59e1f291965f14fbee5172cd83a20f5b856204f`.
  Probe, standalone archive and CMake cache, OpenFHE `pke`/`binfhe`/`core`
  static archives and linked `libomp` fingerprints matched the ingress build
  record; `otool -L` confirmed the intended `libomp` and system libraries.
  No rebuild. From that checkout, with `PYTHON` pointing to the existing
  interpreter, `PROBE` to the matching binary, and `SCRATCH` to a private
  empty ignored directory with at least 3 GiB free:

  ```sh
  PYTHONPATH="$PWD/python" PYTHONDONTWRITEBYTECODE=1 UV_OFFLINE=1 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_DYNAMIC=FALSE \
    OMP_WAIT_POLICY=PASSIVE TMPDIR="$SCRATCH" \
    "$PYTHON" -u -m examples.benchmarks.openfhe_ckks_continuation \
    --openfhe-probe "$PROBE" --evaluator-threads 1 --timeout 1800
  ```

  Seed `1043`, sparse public weights, 896 input channels, two 64-wide Q
  heads, one resident K/V head, and 128-wide O/residual/MLP. Fixture:
  196,608 B; public plan: 106,108,308 B. The independent float64 oracle
  uses causal softmax, exact RMSNorm and SiLU. All 4,096 slots per phase
  passed `5e-5`, including 3,584/3,968/3,968 padding slots:

  | Phase (rows, prefix) | Max absolute error | Phase seconds | Input RMSNorm + QKV/repack seconds | Evaluator cumulative high-water at QKV ready (B) |
  | --- | ---: | ---: | ---: | ---: |
  | Prefill (4, 4) | `4.196797829397747e-7` | 328.030 | 208.156 | 4,541,906,944 |
  | Decode (1, 5) | `4.782534207513345e-7` | 308.628 | 189.359 | 4,655,562,752 |
  | Decode (1, 6) | `4.792557157205779e-7` | 312.805 | 192.868 | 4,677,107,712 |

  Total 960.14 s (960.22 s process wall). Both roles requested, applied,
  and observed one thread at startup. Tower/scale/format checks passed
  (53→44→42→20→19→10→9→4→2; attention V enters at 23). Each phase
  installed 7/2/4/6/6 keys across the five stages above. QKV acquired no
  replacements and held no relin key. Expired key owners retired before
  replacements; point RSS did not always drop immediately. Evaluator
  emptied registries and closed the spool before terminal reply; only the
  client decrypted. Both roles exited zero; scratch was empty and removed.

  Eleven preflight samples had 10,891,608,064–12,158,091,264 B available
  against the 9,219,061,234 B generated launch floor. With 50 ms sampling,
  peaks were 5,573,672,960 B aggregate (driver and roles), 901,152,768 B
  client and 4,677,107,712 B evaluator. Available minimum was
  7,810,416,640 B; normal pressure, zero swap-used or swapout growth, and
  zero telemetry errors through retirement. Generated reserve remained
  1 GiB and the sampled aggregate cap 8 GiB.

  Logical evaluator spool traffic was 2,755,657,728 B written (8.87203 s)
  and 11,022,630,912 B read, including 8,266,973,184 B reloads. Process
  block counters were 0/0; physical spool I/O and allocation were
  unmeasured. Ciphertext upload/download were 150,994,960/4,194,312 B per
  phase (452,984,880/12,582,936 B total), excluding the public plan and
  key ingress. The ordinary log, including transition RSS and time, is
  `target/openfhe-v1.6.1/continuation-generated-stage-local.log` in the
  isolated checkout. This qualifies generated partial-layer arithmetic
  and successful custody only.

  **First checkpoint-backed control (unrun).** Keep the same
  43-bit profile, one thread, six fixed tokens and layer-0 slices listed
  above. Add `--checkpoint "$LOCAL_SNAPSHOT"` to the command. Lock the
  local `Qwen/Qwen2.5-0.5B-Instruct` snapshot at revision
  `7ae557604adf67be50417f59c2c2f167def9a775`, with one unindexed
  `model.safetensors` and `config.json`. Before launch, verify and freeze
  the actual snapshot files against the same-revision pins in
  [`gkm_width_audit.py`](../../examples/benchmarks/gkm_width_audit.py):
  weights `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`,
  config `18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45`
  (SHA-256); use local files only. The continuation reader checks the
  directory revision name, config geometry, single-shard form and each
  selected tensor's BF16 type and exact shape. It verifies both hashes
  with bounded reads and keeps the verified descriptors open through slice
  extraction. Snapshot entry and target identities are checked before and
  after each read, and again before closing the staging files.
  Before key generation, require plan admission and independent oracle
  construction: trained post-norm gain 16, scaled RMS envelope `[0.5, 2]`
  and SiLU gate envelope `[-3, 3]`, plus existing input and attention
  range checks. Refuse on any mismatch.

  The bound checkpoint-only run at `3f62ff89` verified the pinned source,
  then refused at post-attention RMS energy before any native role started.
  The log did not identify miss direction. The post-RMS denominator
  is 128: the signed residual contains the first 128 skip channels and the
  contribution from two query heads through the corresponding O slice.
  Gamma multiplies after normalization; omitted channels do not contribute
  to the energy. The generated degree-12 profile uses gain 64; the trained
  profile still uses 16 with the same scaled interval and stays gated.
  Quote and compiler bind the public profile identity, epsilon and packed
  geometry; admission checks exact total plan bytes, the public post-RMS
  program, and the digest of the staged plan including model coefficients.
  The trained plan is 36 B shorter; its original two-copy allowance stays
  in the resource quote.

  A public proof must cover every admitted row, including the upstream
  ciphertext error allowance. One sufficient route: prove a lower bound
  on the skip's 2-norm and a smaller upper bound on the projected attention
  2-norm; their positive difference, less the propagation margin, gives
  a residual-norm lower bound by the reverse triangle inequality. A
  direct interval or certified enumeration of a declared public domain
  could also establish separation from cancellation. No such positive
  bound has been established for the trained slice; epsilon alone gives
  scaled energy `0.000256` at gain 16. A refusal or measured private range
  cannot select a replacement profile.

  The error proof must bound approximate attention and skip error first.
  For exact residual `r` and upstream error `d`, the energy error is at
  most `(2||r||₂||d||₂ + ||d||₂²)/128`; the interval must contain both
  energies. Bound inverse-root sensitivity by `1/(2 L^(3/2))` using the
  lower unscaled energy `L`, then add the polynomial, encoding and CKKS
  errors. An inverse-root relative error `η` alone contributes at most
  `η sqrt(128) ||gamma||∞` to the normalized row's 2-norm. Propagate
  through the gate and up weight norms; for gate `g` and up vector `u`,
  bound gated-product error by
  `||u_approx||∞ L_SiLU ||Δg||₂ + ||SiLU(g)||∞ ||Δu||₂`, with
  `L_SiLU` covering the admitted interval. Add the SiLU approximation,
  down-projection, skip, and circuit errors and require the existing
  `5e-5` terminal maximum, including padding. The generated dense oracle
  and mocked terminal check test the contract; they do not establish a
  trained error budget or new encrypted parity.

  **Public all-vocabulary certificate, generated reference only.**
  `examples/benchmarks/openfhe_post_rms_certificate.py` binds the complete
  ordered miniature vocabulary and the selected input gamma, V weight and
  bias, and O weights by SHA-256, and binds the fixed generated geometry
  and profile. It uses exact rational arithmetic and an enclosing binary
  grid for square roots. For each head, extrema over the entire vocabulary
  enclose that head's projected V convex hull in a coordinate box. For
  each skip row, the sum of the two boxes shifted by that skip encloses
  every causal attention output for that row. The distance to the box
  gives a lower norm bound; its farthest corner gives an upper bound.
  This deliberately ignores correlations between heads and tokens, so
  failure to certify cannot prove a real row falls outside the interval.
  Subtract/add a required uniform upstream L2 error at the norm bounds,
  then square, divide by 128, add epsilon and scale. Only global bounds,
  status and public bindings are reported. The generated cancellation
  witness attains the epsilon floor, and a separate two-token witness
  fits the unchanged generated `[0.5,2]` interval.

  **Proposed one-shot pinned certificate pass (not yet implemented or
  authorized).** After review of a batched outward-rounded backend and
  a bound for the upstream error, use this plan-only interface:

  ```sh
  HF_HUB_OFFLINE=1 UV_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    timeout -k 10s 300s .venv/bin/python -u \
    -m examples.benchmarks.openfhe_post_rms_certificate \
    --checkpoint "$LOCAL_PINNED_QWEN_SNAPSHOT" \
    --profile openfhe-post-rms/checkpoint-v1 \
    --uniform-upstream-bound "$REVIEWED_RESIDUAL_ERROR_CERTIFICATE"
  ```

  One process, one worker, ascending public vocabulary IDs, pinned
  snapshot and config digests above. Verify the digest and stream reads
  from the same held descriptors through final identity and resource
  checks. No selected prompt/decode tokens, Q/K, MLP tensors, evaluator,
  keys, private range reports, or retry. Retain only the first 128 BF16
  skip channels per vocabulary entry (38,895,616 B), per-head projected
  extrema, and the current batch (e.g. 256 rows); once the extrema are
  final, scan the retained skip buffer and retire it before publication.
  Logical source work: 988,097,824 B for the shard digest, 272,269,312 B
  for token embeddings, and 149,376 B for the small BF16 tensors,
  totaling 1,260,516,512 B plus bounded config/header reads. Center dot
  products require 11.20 billion multiply-add pairs; enclosing dot
  errors with absolute dot sums roughly doubles this to 44.81 GFLOP,
  plus row norms and box distances. Bound the error of the actual
  binary64 reduction and outward-bound root/divide, or use a verified
  directed kernel. Do not use the generated rational reference for this
  full-size scan.

  Planning envelope: 512 MiB process basis (including interpreter,
  monitor, skip cache, interval working arrays and slack), 25% margin,
  the full shard/config page-cache allowance, and 1 GiB host reserve
  total about 2.55 GiB. Keep the existing **2,894,798,112 B** staged
  launch floor, normal pressure, 1 GiB ongoing reserve, 8 GiB sampled
  aggregate RSS and zero swap growth through final publication. No
  spool or runtime scratch is needed. A single-worker budgeting rate of
  0.25–2 GFLOP/s for the interval work gives about 22–180 s for arithmetic;
  plan 1–5 min including digest/I/O and monitor overhead. These are
  unmeasured planning estimates; size the actual reviewed implementation
  before authorizing the one shot.

  The required upstream evidence must bind the checkpoint, packed
  geometry, public token domain, causal shapes, scale/levels and circuit
  digests to a uniform residual L2 error. A generated terminal maximum
  cannot supply that bound. Even `fits` certifies only post-RMS energy:
  qualifying terminal error separately requires a verified approximation
  bound including coefficient rounding, CKKS propagation through RMS and
  SiLU, gate/up/down norm bounds, the independent gate-envelope check,
  and terminal parity including padding. The checkpoint launcher and
  its trained refusal remain unchanged.

  **Batched generated control.** `openfhe_post_rms_batch.py` copies and
  hashes each ordered block before use, hashes the same owned operand
  copies used by the arithmetic, and verifies the complete digest
  before returning any report. At most 256 embedding rows enter the
  numerical kernel at once. Binary64 products, adds, divide, and square
  root are rounded outward with `nextafter`; the kernel assumes
  IEEE-754 arithmetic with gradual underflow and avoids BLAS reductions.
  Nonfinite intermediate arithmetic refuses; a conservative bound can
  also refuse an exact endpoint rather than claim a fit. The independent
  rational reference verifies containment, cancellation and signed
  reductions. Missing uniform error refuses; a finite error too large
  for the available margin yields `not-certified`.

  A dense generated 256-row control on this host took 0.178 s without
  tracing and used 11,946,880 B peak traced allocations in a separate
  traced call (excludes imported runtime and caller-owned inputs).
  The 151,936-row scan has 594 batches and 11.20 billion dot terms;
  each interval term uses two products, two additions and four
  `nextafter` roundings (about 89.62 billion element operations before
  norms and bounds). Linear scaling of this control gives about 106 s
  for the scan before pinned I/O; the 1–5 min envelope is an estimate.
  The generated reference retains binary64 skip rows (155,582,464 B
  at pinned size) and takes an in-memory array; a pinned adapter must
  stream verified BF16 batches and retain 38,895,616 B of BF16 skip
  rows, expanding only the current skip batch. Never materialize the
  full embedding table as binary64. Observe one owned process from
  before checkpoint discovery/open through digest, reads, both passes,
  descriptor retirement, staged report, fresh final sample and
  monitor join; publish only after acceptance. Reuse the existing
  staged headroom floor and pressure/swap/RSS guards.

  **Minimum upstream proof facts.** Bind token domain, causal and
  padding layouts, checkpoint and geometry, packed program and
  coefficient digests, and CKKS scale/tower parameters. For each head
  require uniform `Vmax`, `δV`, approximate attention weight L1 norm
  `A`, and L1 weight error `δp` relative to exact softmax. Then
  `δhead <= A δV + Vmax δp + δweighted_sum`. Derive `δp` from
  uniform Q/K bounds and their errors (including RoPE and centered
  score error), the admitted score interval, and approximation,
  positivity/denominator and CKKS evaluation bounds for the exp,
  squaring and reciprocal recipe. `δV` needs the input RMS interval
  over the public domain, its approximation bound, gamma/V norms,
  and input/encoding/circuit errors. Finally require both O-block
  operator norms and projection/skip/merge error, giving
  `δres <= δskip + δprojection+merge + sum_h ||O_h||₂ δhead_h`.
  With public exact residual norm bounds `L,U` and unscaled energy
  interval `[a,b]` (`a > epsilon`), the available uniform error
  budget is `min(L - sqrt(128(a-epsilon)), sqrt(128(b-epsilon)) - U)`,
  verified with directed arithmetic. A negative budget cannot
  certify even zero error. Current sampled generated parity provides
  neither uniform trained score/denominator bounds nor per-node
  CKKS error or uniform residual error; it cannot fill these inputs.

  **Public-model screen (ideal residual only).** This
  separate diagnostic intentionally uses zero upstream inflation. A
  `not-certified` result means the box enclosure cannot establish the
  frozen range; it does not establish that any actual row violates it.
  A `fits-ideal` result reports only the lower bound on global residual
  L2 error margin available to a future proof. Neither outcome changes
  trained admission or qualifies CKKS/terminal error. The frozen run
  verified the isolated controller imports and installed
  resource-observer `pllm/_native.abi3.so` SHA-256
  `3c85c3f22afbc3dc6734fc771b0a0fc781d38eb5e61badeefb3295d59a00659f`
  before invoking once with the absolute Python path from the existing
  environment. From the frozen checkout with `PYTHON_BIN` set to that path:

  ```sh
  HF_HUB_OFFLINE=1 UV_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    PYTHONPATH="$PWD/python:$PWD" timeout -k 10s 300s \
    "$PYTHON_BIN" -u -m examples.benchmarks.openfhe_post_rms_ideal_screen \
    --checkpoint "$LOCAL_PINNED_QWEN_SNAPSHOT"
  ```

  Use the above exact config/shard SHA-256 pins and revision. The same
  verified descriptors supply all reads; recheck path/descriptor identity
  around each bounded read and at retirement. The 256-row streams retain
  only the first 128 channels in BF16 (38,895,616 B) plus current working
  arrays, with no spool. Full-row O reads add 196,608 B over the
  selected-column byte estimate, for 1,260,713,120 B of logical reads
  plus config/header. No prompt, feedback, row decisions, or individual
  statistics are emitted. The work budget is 285 s checked through
  staging, and the outer timeout bounds a stalled call. The scope uses
  live host observations (2,894,798,112 B launch, 1 GiB ongoing, 8 GiB
  sampled aggregate RSS, normal pressure and zero swap growth). Both
  descriptors retire before the report is staged in memory; fresh final
  acceptance and monitor join precede the single stdout report.

  Frozen commit `b7f193562d2958c1c4644ef86915c4b74720bd1f`, tree
  `c773cf6abd988b74b4de612ed44269365f17773e`: the verified 151,936-entry
  scan exited 0 with **`not-certified`**, scaled enclosure
  `[0.00025599999999999993, 0.7052141270091181]` against `[0.5, 2.0]`.
  The ideal upper bound fits; the lower certificate reaches the
  epsilon-only floor. This says nothing about whether any actual row
  violates the range. No positive upstream error margin was established.
  The run took 98.20 s with `/usr/bin/time -l` maximum RSS 156,663,808 B.
  Preflight had 55,370,924,032 B scratch free and
  11,263,557,632–11,275,763,712 B available headroom. Post-retirement
  headroom was 11,574,050,816 B. Pressure was normal at preflight and
  retirement; swap used (2,294,087,680 B) and cumulative Swapouts
  (92,303,281 pages) were unchanged at those observations. In-run
  resource acceptance passed; the aggregate-only report does not
  expose sampled minimum headroom. The isolated checkout was removed
  and no screen or probe remained. Log:
  `target/openfhe-v1.6.1/ideal-screen-bound-b7f19356.log`.
  No unchanged retry.

  **Tighter public-only lower certificate audit.** Let `s_i` be the
  skip, `v_j` the shared V for vocabulary entry `j`, and `O_h` the
  two output blocks. For each `i` find a nonzero direction `d_i`.
  For a verified upper bound `D_i >= ||d_i||₂`, the ideal residual
  has norm at least
  `max(0, (d_i·s_i + sum_h min_j (O_hᵀd_i)·v_j) / D_i)`.
  This uses the true projected V hulls instead of their coordinate
  boxes; each head may still choose different convex weights. Without
  the self constraint, optimizing unit directions gives the
  distance of the shifted Minkowski sum from zero when the distance
  is positive. Solver directions are proposals only: a verifier
  recomputes all support minima, skip products and direction norms
  with outward rounding, refusing nonfinite arithmetic. Exact
  generated witness: with zero skip, shared V points `(1,0)` and `(0,1)`,
  and both O blocks `I/2`, the box contains zero, while direction
  `(1,1)` proves norm at least `1/sqrt(2)`.

  Causal self inclusion further restricts each head. For a row at
  position `t` (zero-based), if `score_other-score_self <= Δ_h(t)`
  uniformly, the self weight is at least
  `α_h(t) = 1/(1 + t exp(Δ_h(t)))`. In each directional minimum,
  replace `m_h` by `m_h + α_h(t) ((O_hᵀd_i)·v_i - m_h)`.
  This improves the bound only where self projects strictly above
  the support minimum. A uniform score interval supplies a gap
  bound; a sharper one can target the score difference directly.
  Bound exact scores using the pinned Q/K biases and weights, input
  normalization, position-specific RoPE, score scale and the
  signed self term. A generic norm bound gives
  `Δ <= 2 Qmax Kmax / sqrt(64)`; a large gap makes the improvement
  negligible. Any ideal score gap used here is separate from the
  approximate softmax and CKKS error proof above. In an exact
  generated two-token example with equal logits, skip `1`, self V
  `0`, other V `−1`, and both O blocks `1/2`, the free hull gives
  lower bound zero and the self constraint raises it to `1/2`.
  If both entries instead repeat the token with skip `1` and V
  `−1`, the residual is exactly zero even with self inclusion.
  These witnesses use rational values, with unused coordinates
  zero; they establish possibility, not trained geometry.

  **Necessary condition and cost.** For every public token allowed
  in an all-equal causal prefix, the exact residual is
  `s_i + (O_0 + O_1) v_i`, regardless of Q/K scores. The first
  causal row has the same property. Any certificate over the full
  vocabulary and all causal prefixes must therefore put every such
  norm in `[0.4998719836…, 0.9999359980…]` even for zero upstream
  error; for a positive **uniform L2 error budget** the endpoints
  move inward by that budget. A directed check of this necessary
  condition adds only `N` self projections/norms to the existing
  streaming V pass. It needs neither an all-pairs scan nor any
  selected prompt rows. An outward interval lying wholly outside
  proves a failure of the public domain condition; an interval that
  straddles an endpoint is inconclusive. No pinned check was
  performed in this audit.

  **Streamed necessary-condition screen.** The ideal-screen command
  above also accepts `--repeated-tokens`. That mode reads the same
  pinned source and streams all BF16 embedding rows from the same
  verified descriptor, without retaining a skip table or using a spool.
  For each batch, the outward-rounded V and both O-block projections
  yield a row-local residual interval; distances to its nearest and
  farthest corners bound scaled energy. The report exposes only
  enclosures for the global minimum and maximum, the public source
  and profile, and the status. It reports `refused` only when the
  minimum's upper bound is strictly below the domain or the maximum's
  lower bound is strictly above it. It reports
  `passes-necessary-condition` when both extrema fit, or `indeterminate`
  when neither a fit nor a violation is proved. All rows are consumed
  before report publication, even when an early row proves refusal.
  Generated BF16 controls exercise fit, lower and upper refusals,
  endpoint overlap, source replacement, digest mismatch, deadlines and
  final resource acceptance. A separate high-precision signed control
  checks both extrema against independent arithmetic.

  For the one-shot pinned screen use the previous ideal-screen command
  with `--repeated-tokens` added, the same local source/import pins,
  work budget, staged launch quote and supervision. Source logical
  read volume is unchanged; active numerical storage now depends on
  the batch size rather than the vocabulary length. No native roles
  or keys are used. A pass leaves general causal prefixes, the uniform
  CKKS error allowance and the composed terminal tolerance unqualified.
  Use the absolute local Hugging Face snapshot path shown below, not
  a repository ID. Its revision, shard symlink target and file sizes
  were checked without opening model payloads; config and shard digest
  verification stays in the admitted command. Run from the isolated
  repeated-token revision (`940fedda`), with the prior wheel's native
  observer present in that checkout's `python/pllm/` as in the prior
  screen. Check import origins and the observer digest before launch:
  this worktree's in-place extension shadows the pinned wheel extension,
  and importing everything from the wheel would select a different
  benchmark resource controller.

  **Checkpoint-free replacement control.** With gain still 16, compare
  inverse-root polynomials on scaled energy `e = 256*(mean(r²) + epsilon)`.
  The comparison target is uniform relative error `|sqrt(e)*p(e) - 1|`
  at most `1e-7`, before noise and terminal-error propagation. On
  `[5/32, 3/4]`, balanced degree-16 Chebyshev evaluation has analytic
  series-tail bound `3.10e-8` before coefficient rounding. On 131,074
  generated uniform and endpoint-heavy samples, the 43-bit rounding
  surrogate gives maximum `1.56e-8` versus `3.53e-2` for the old
  polynomial. The packed quote gives 103 post-RMS operations (limit
  128), 19 input and 10 output towers, with unchanged rotation and
  relinearization keys. This is conditional on a certified inflated
  energy interval: even ideally the replacement requires residual
  norms at least `0.2792794…`. Neither repeated-token extrema alone nor
  a generated grid can establish that lower bound for general prefixes.

  The broad control `[2^-12, 3/4]` contains the prior public ideal box,
  but has only `1.18594e-5` scaled energy of spare room below its
  epsilon-only floor. Any degree-64 polynomial has uniform relative
  error at least `2.37e-4` there, from its first omitted Chebyshev
  coefficient. Degree 440 reaches `2.49e-8` sampled error but quotes
  2,223 operations and 19 → 5 towers, exceeding the operation cap and
  leaving too few towers for the frozen MLP. If the narrow domain is
  ruled out, the broad interval needs a different schedule or refresh
  contract; it is not a drop-in profile. Run the generated comparison:

  ```sh
  PYTHONPATH="$PWD/python:$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    "$PYTHON_BIN" -m examples.benchmarks.openfhe_post_rms_domain_control
  ```

  **Replacement control after the repeated-token refusal.** The retained
  all-vocabulary scan places the smallest and largest ideal energies near
  `0.008201011865` and `0.153432303384`. Both are below `5/32`. An assumed
  upstream residual L2 allowance of `1e-3` inflates the necessary control
  envelope to approximately `[0.00795090, 0.15454129]`; use
  `[1/128, 5/32]` for generated samples. This allowance is a stress
  assumption. It does not certify an encrypted input error or the range
  of mixed-token prefixes. The prior public box, with the same allowance,
  still reaches the epsilon floor and has upper bound about `0.707591`.

  | Generated arm | Sampled inverse relative error | Post ops / 128 | Post input → output → terminal towers |
  |---|---:|---:|---:|
  | Balanced degree 35, 43-bit, repeated control | `1.87e-8` | 198 | 19 → 8 → 0 |
  | Blocked degree 35, 43-bit, repeated control | `1.87e-8` | 114 | 19 → 9 → 1 |
  | Blocked degree 35, 42-bit, repeated control | `1.87e-8` | 114 | 20 → 10 → 2 |
  | Degree 18 + one Newton step, 42-bit | `5.18e-9` | 84 | 20 → 8 → 0 |
  | Degree 10 + two Newton steps, 42-bit | `2.50e-10` | 70 | 20 → 6; exhausts before terminal |
  | Blocked degree 440, 42-bit, broad control | `2.48e-8` | 933 | 20 → 7; exhausts before terminal |

  The repeated-domain blocked polynomial has a `3.75e-8` ideal
  relative bound before coefficient rounding (`4.24e-7` normalized L2
  per unit max gamma against the same-input ideal). In contrast, the
  assumed upstream allowance alone gives a conservative normalized L2
  bound of `0.180` per unit max gamma. Neither result establishes terminal
  CKKS accuracy. The 42-bit blocked post schedule peaks at 193 live
  towers (limit 195), needs no new keys, and quotes 6.96 GiB aggregate
  peak, 8.59 GiB launch headroom and 2.60 GiB coefficient spool under the
  existing owner assumptions. It cannot run in the current 43-bit
  composed probe. The Q54 upstream quotes also exceed the existing
  input RMS (685 vs 671) and attention (442 vs 430) live-tower limits.
  A full continuation needs separate validation of those stages.

  The existing two-iteration sparse refresh is a different context with
  19 evaluation keys, restores four towers before the terminal square,
  and measured `3.15e-6` absolute error after that square on its own
  generated control. That evidence does not establish the depth,
  precision, or key/live-memory fit of an RMS refresh composition.
  First discriminate the 42-bit blocked option with a generated,
  Qwen-shaped **post-only** RMS+MLP comparison at the 20-tower entry:
  endpoints and margin, inactive lanes, independent high-precision
  oracle, terminal-only decryption, and unchanged resource/error gates.
  Mixed-token certification remains independent. Reproduce the
  checkpoint-free comparison with:

  ```sh
  PYTHONPATH="$PWD/python:$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    "$PYTHON_BIN" -m examples.benchmarks.openfhe_post_rms_replacement_control
  ```

  **Mixed causal rows: exact discriminator.** Write `r_i = s_i +
  Σ_h O_h v_i` for the repeated residual and `d_h = Σ_{j<t}
  p_h(j) O_h(v_j-v_i)` for a head's change, where `i` is the current
  token and `j` indexes earlier positions. The mixed residual squared norm
  differs from `||r_i||²` by
  `2 r_i·(d_0+d_1) + ||d_0||² + ||d_1||² + 2 d_0·d_1`.
  Repeated extrema bound none of these terms: the signed residual cross
  term can erase or amplify the skip-plus-self signal, and the two head
  changes can cancel or align even though they share V. Causal self
  inclusion alone imposes no useful upper bound on non-self mass.

  With gain 16, width 128 and an assumed uniform upstream L2 error
  `0.001`, the ideal norm must be in `[0.0624674710721,
  0.2782794299622]` to contain the whole error ball in `[1/128, 5/32]`.
  At the outer bounds of the retained repeated extrema, only
  `0.00056035` of downward and `0.00153379` of upward norm slack remain,
  respectively. The corresponding one-sided limits on the squared-norm
  change above are about `−7.03210e-5` and `+8.51289e-4`.
  A per-head triangle bound can prove containment if it clears both
  limits, but loses direction and cross-head cancellation information.
  A causal directional support bound as above can prove a tighter lower
  bound if verified score-gap and support data exist; the measured public
  box's epsilon floor and inflated upper `0.707591` clear neither end.
  An inconclusive proof enclosure does not refute the domain.

  The exact generated control uses a 128-wide row with one nonzero
  coordinate, shared V coordinates `(0, 1/4, -1/4)`, O blocks `1/2`,
  and per-token skip `1/8 - v_i`. All logits are zero. Every repeated
  row has energy `0.031506` and passes even with the error ball. Across
  the six ordered distinct-token pairs, the second causal row's
  minimum and maximum are `0.000256` and `0.281506`;
  each end has a witness outside the target for the entire error ball.
  This shows why the repeated result cannot imply general containment;
  it establishes no trained-model extrema. Reproduce with:

  ```sh
  PYTHONPATH="$PWD/python:$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    "$PYTHON_BIN" -m examples.benchmarks.openfhe_post_rms_mixed_control
  ```

  **Single-distractor screen, pending separate checkpoint admission.**
  The existing verified-descriptor stream now supports retaining an internal
  shortlist of the 32 smallest and 32 largest repeated energy bounds
  (lower endpoint ascending and upper endpoint descending; deterministic
  token-order tie break). For each ordered pair of distinct shortlisted
  tokens, use one as current token and fill all previous slots with it
  except a single occurrence of the other token. Enumerate all 15
  `(earlier position, current position)` pairs over the six-position
  geometry: at most 60,480 mixed rows. Bound exact-source input RMS and
  biased Q/K/V with outward binary64 operations. For RoPE, bisect the
  32nd root of `theta^-k` on a rational grid and bound the sine/cosine
  Taylor remainder and angle uncertainty. Softmax uses a common exact
  shift, degree-14 outward interval Taylor with remainder below
  `2^-54` on `[-750/2048, 0]`, then eleven outward squarings. For
  shifted scores below `-750`, use zero below and `exp(-750)` above;
  if the denominator cannot be bounded away from zero, use `[0,1]`
  for distractor mass. Bound both O blocks and skip with
  `O_h v_i + p_h(distractor) O_h(v_j-v_i)` for each head.
  Identical tokens at different positions can have different logits.
  The independent Decimal80 oracle computes absolute RoPE with decimal
  powers and sums all causal values explicitly for each generated
  candidate. The command publishes only independent aggregate min/max
  enclosures, whether either end refutes ideal containment or the assumed
  error-ball contract, and whether interval overlap prevents a decision.
  `refused-ideal` requires a strict nominal witness;
  `refused-uniform-error-ball` refutes a proof based solely on the assumed
  uniform error radius. An overlapping enclosure without either witness
  yields `inconclusive` unless containment of the whole error ball is
  proved, in which case the result is `passes-screened-family-only`.

  **Quote and offline command.** At most `64*63*15 = 60,480` mixed
  rows, in at most 240 candidate blocks of at most 256 rows. The
  authenticated scan reads the same 151,936 embedding rows once, plus
  344,448 B for selected Q/K weights and biases; total logical reads
  are at most **1,262,122,536 B** including the whole-shard digest pass
  and worst-case config/header. No reread for retained rows and no spool.
  The 64 retained binary64 rows occupy 458,752 B. The full-count
  generated candidate stage took 1.28 s wall and 57,622,528 B peak RSS
  (including imports) on the arm64 host. Use **125 s** as a planning
  estimate based on the historical 107.85 s repeated scan, the
  generated timing and 15 s allowance for ranking, extra slices and
  variance. This is not a bound or a pinned-source measurement.
  Retain the existing staging quote (832,942,080 B estimated RSS
  including margin, 2,894,798,112 B available at launch, 1 GiB ongoing,
  sampled 8 GiB aggregate cap, normal pressure and zero swap growth),
  285 s cooperative and 300 s external deadlines. Use the isolated
  launch below: the ordinary checkout's ignored extension can shadow
  the reviewed installed observer.

  Prepare once from the repository root. The detached checkout uses
  `58d1cab7969ae541a012159eee88f9482c60a7cd`, tree
  `3503b5ac1375f7f0bfcfd6cc708eeaaddb8d9dea`. Its only untracked entry
  must be the observer link. Keep the installed environment and checkout
  frozen between preparation and execution.

  ```sh
  REPO="$PWD"
  ROOT="$REPO/target/openfhe-v1.6.1/single-distractor-58d1cab7"
  PYTHON_BIN="$REPO/.venv/bin/python"
  LAUNCHER="$REPO/examples/benchmarks/openfhe_post_rms_bound_launch.py"
  git worktree add --detach "$ROOT" 58d1cab7969ae541a012159eee88f9482c60a7cd &&
    ln -s "$REPO/.venv/lib/python3.13/site-packages/pllm/_native.abi3.so" \
      "$ROOT/python/pllm/_native.abi3.so"
  ```

  The launcher uses `-I -S -B` to exclude ambient `PYTHONPATH`, cwd and
  site startup hooks. It verifies CPython 3.13.15 executable SHA-256
  `7710b0490e6af648676d7ad163fa1d54bffb75d8505162609a1c3c9b76e1929d`,
  `pyvenv.cfg` SHA-256
  `7679d7a918c6bd2fa0996c5356807a39aab3a41f81fdb8c91b91f549130c7545`,
  tracked source identity, reader/controller file digests, and resolved
  observer path and SHA-256
  `3c85c3f22afbc3dc6734fc771b0a0fc781d38eb5e61badeefb3295d59a00659f`.
  It verifies loaded module origins in the same process before calling
  the frozen screen. `--binding-only` stops there; `--generated` runs
  the 60,480-candidate control without a model path. Both passed.
  Pointing the observer link at the original source-tree extension
  (`f9de6f73…`) exited 2 before load.

  After separate admission, set `LOCAL_PINNED_QWEN_SNAPSHOT` to the
  reviewed absolute path and run once. Final supervisor acceptance
  still follows descriptor retirement.

  ```sh
  printf '%s  %s\n' \
    3e571995f360676f0d1d521a213ba141bb2a7c0f5b7e0bbdee139d7feba004e8 \
    "$LAUNCHER" | shasum -a 256 -c - >&2 &&
    HF_HUB_OFFLINE=1 UV_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
    /usr/bin/timeout -k 10s 300s "$PYTHON_BIN" -I -S -B -u "$LAUNCHER" \
    --root "$ROOT" --interpreter "$PYTHON_BIN" --checkpoint "$LOCAL_PINNED_QWEN_SNAPSHOT"
  ```

  To reproduce the generated timing, run
  `python -m examples.benchmarks.openfhe_post_rms_single_distractor`
  with the same import paths and thread settings. Review must cover
  interval primitives, shortlist/source custody and final report gating.
  The screen does not qualify upstream CKKS error, arbitrary prefixes,
  or the separate `e6c63672` native control.

  At pinned size, direct two-head support for one direction per
  skip requires `2*N²` 64-wide dots (46.17 billion dots,
  2.95 trillion dot terms), before search or outward rounding.
  A fixed bank of `K` shared directions reduces verification to
  `2*K*N` 64-wide support dots plus `K*N` 128-wide skip dots and
  self corrections; it may miss separating directions. Exhaustive
  QK bounds are likewise quadratic per allowed position pair
  (15 strictly earlier pairs across six positions). Prefer a
  streamed necessary-condition check and a small public direction
  bank only if further work is justified. Any future prover must
  bind the exact source digests and descriptor custody, vocabulary
  and repetition rules, causal and padding geometry, slice and
  RoPE/score parameters, and verifier arithmetic and direction
  selection; publish only global status and bounds. No such
  attestation exists for this trained slice.

  Pause this trained continuation branch. Neither extra geometric
  precision nor causal self weighting can repair a failed exact
  repeated-token condition. Even an ideal fit would still require a
  uniform upstream CKKS residual error proof within the verified
  margin and the independent composed `5e-5` terminal error proof.
  Keep the trained profile and resource contracts unchanged.

  **Wider post-RMS interval versus private selection (generated only).**
  `python -m examples.benchmarks.openfhe_post_rms_private_blend` compares
  `[2^-12, 3/4]` with three overlapping condition-number-20 bands.
  The single degree-440 inverse root gives `2.48e-8` maximum sampled
  relative error on 32,770 energies. On the eight existing generated
  rows, rounded inverse and SiLU with clear projections give `2.48e-8`
  relative RMS row L2 and `6.63e-8` absolute MLP-plus-original-skip error
  (limits `1e-7` and `5e-5`). This uses oracle energies and checks active
  rows only; it does not measure encrypted reduction, noise or padding.
  The actual RMS plan needs 933/128 records, 275/195 live towers and
  leaves 7 towers instead of 10. Even granting a free affine coordinate,
  19 towers after the square reduction to 12 before residual and gamma
  permit seven product levels (degree at most 128 in energy). The
  degree-128 uniform relative error floor is `1.67e-5`; changing the
  polynomial coefficients alone cannot qualify that full interval.

  For private selection, each degree-35 branch fits in isolation. Sharing
  identical packed operations and providing three **free exact encrypted**
  one-hot labels still costs 305 records and 272 live towers for the
  parallel weighted sum. Mask multiplication leaves 9 RMS towers, hence
  only 1 after MLP versus 2 required. At energy `3/4`, transferring a
  weight of `1.58e-99` from the valid high polynomial to the extrapolated
  low polynomial consumes an entire `1e-7` relative-error budget in
  ideal arithmetic. An approximate selector needs bounded off-band
  branches as well as a priced selection circuit. These results reject
  the two constructions, not all possible range reductions.

  **Checkpoint-free range-reduction decision.** Reproduce with
  `PYTHONPATH=python:. .venv/bin/python -B -m examples.benchmarks.openfhe_post_rms_range_reduction`.
  Two schedules were priced against the same 20-tower residual, 128 post
  records, 195 live towers and 10-tower RMS output required for the MLP/skip:

  * A broad degree-226 seed plus one Newton step has ideal inverse relative
    bound `3.71e-8` before coefficient rounding and sampled rounded error
    `9.02e-9`. It uses 509 records, peaks at 272 towers and consumes 15
    levels, leaving five. No conversion is needed. The existing two-iteration
    refresh uses a different basis and 19 keys, returns only four towers
    and measures `3.15e-6` absolute **post-square** error on its own control.
    It cannot be inserted as a same-context ten-tower restoration.
  * Private range reduction needs only one degree-35 polynomial **if**
    exact selection supplies correlated encrypted factors `s` and `sqrt(s)`,
    with `s` in `{64,4,1/4}` and `sE` in `[1/64,5/16]`. Fold the public
    coordinate multiplier into the first returned factor; multiply the
    residual by the second in parallel. The CKKS portion then costs 116
    records, 192 live towers and ten levels (20 → 10 → 2 including MLP).
    Sampled inverse relative error with correct factors is `1.88e-8`;
    this excludes conversion, residual error and RLWE noise. The quote
    assumes consumable inputs, with no conversion workspace or transport.
    It is **not admitted**: each phase needs one protected packed energy
    export, two private threshold decisions and two correlated CKKS factor
    returns. The present unary entry cannot ingest them. No unpriced
    conversion or approximate off-band label counts as a pass.

  `crates/pllm-core/src/puma/conversion.rs` computes private signed MSBs on
  replicated three-party ring shares. Its compact form assumes a proven
  signed bucket. `crates/pllm-garble/src/fusefss_backend/composition/norm.rs`
  computes an exact private exponent/index on A50 codes under a public
  range assumption; its Q12 table is not the CKKS inverse-error contract.
  `crates/pllm-garble/src/shared_centered_lift.rs` binds dealer-aided
  canonical BFV residues, not approximate CKKS slots. None authenticates
  conversion from this CKKS phase, basis and residual or the paired return
  under its key epoch. The current replay digest proves the same skip
  ciphertext returns, not that third-party factors derive from that frame.

  Cheapest evidence that could reopen range reduction: identify an **existing**
  same-trust conversion contract and use generated boundary rows to bound
  total ingress error inside the overlaps, reject crossed residuals, phases
  and factor pairs, and price its full custody/return lifetimes in the three
  remaining live towers and twelve remaining records, with no serial level
  to spare. Without that contract, prefer a tighter public same-residual
  energy enclosure that eliminates selection. Neither decision changes the
  separate native queue.

  **Separate queued native packet:** generated 42-bit repeated-domain
  RMS→MLP+skip only, commit `e6c636721bfe00cd22c64babf3b1668c2b73f964`,
  tree `9b32f41526578e3ce039494c924d5f6f830d81a7`, command and artifact
  binding in `benchmarks/native/openfhe_refresh/README.md` at blob
  `8ee45e667a2c1014937d2844793f20c600dac3a8`. Requires a separate serial
  handoff, clean frozen checkout, linked-probe verification and unchanged
  9,219,061,234 B launch floor. Neither wider construction enters that run.

  **Generated numerical follow-up (no trained coverage).** The zero-operation
  run at `84d1b0a3` (`target/openfhe-v1.6.1/identity-only-84d1b0a3-log.zynLmyQc/`)
  echoed the same generated input at 20 towers and fresh clear RMS at 10
  towers. Two fresh-key replicates of both phases exceeded the `1e-7` RMS
  row bound on **8 of 16 rows** after propagating the decoded active entry
  slots through clear RMS. The same rows failed in both replicates (0/1 in
  the endpoint phase, 0/2 in the extrema phase). Peak relative L2 was
  `1.8613e-7`, almost entirely orthogonal (`1.8610e-7`; peak absolute signed
  parallel component `5.331e-9`). Fresh terminal identity passed all 16
  rows and all padding checks (maxima `1.025e-9` and `4.029e-9`).

  Both earlier composed runs failed all eight RMS rows and both padding
  checks: `044f1d80-bce600/positive.log` reached `5.729e-7` row L2 and
  `1.067e-6` padding; `45c211d3-terminal-diagnostic/terminal.stderr` reached
  `8.457e-7` and `6.595e-7` (MLP max error `2.082e-7`, within `5e-5`).
  Binary64 replay of the same serialized RMS programs gives `1.875e-8`
  and `1.711e-8` phase maxima, with exactly zero padding. Entry-path error
  is a plausible active-row contributor. These independent echoes include
  their own randomized REAL decode error, exclude inactive lanes from
  the propagation check, and do not carry the composed ciphertext's
  noise. They cannot isolate ingress encryption, explain composed padding,
  or be subtracted from the composed errors.

  Both native paths encode the same feature-major `128 × 32` slot layout
  at the scheduled level, with degree one and symmetric encryption. The
  wire preserves the nominal per-level scale and both RNS polynomials;
  receive restores the metadata, and the client uses OpenFHE REAL decode
  directly. The REAL decoder applies the actual scale and estimates and
  adds noise from the decoded polynomial before the slot FFT. The packed
  evaluator doubles four times (slot gain 16), squares, reduces over
  feature rotations in multiples of 32, applies the energy affine map
  and inverse-root polynomial, multiplies by the gained residual, then
  applies gamma and the inactive-lane mask together. Multiplications
  reduce once; each result must match the scheduled basis and scale
  before its metadata is canonicalized. The evidence gives no basis for
  changing packing or scale: the clear program matches the layout and a
  scalar correction cannot remove the observed orthogonal error.

  **Next discriminator, generated only.** The clear reference in
  `examples/benchmarks/openfhe_rms_stage_diagnostic.py` binds the fixture and
  plan hashes and names four result records in each 114-record RMS program:
  square (5, 19 towers), feature sum (21, 19), pre-mask (113, 11), and
  masked (114, 10). Neither the accepted `84d1b0a3` probe (SHA-256
  `0798d8e269290c80ccd9af879cd2287dc278708c88195248bdf150001129c8e2`)
  nor the prior composed diagnostic can return records 5, 21 or 113.
  The identity selector only echoes, and the post-MLP selector requires
  the full program and fixes the reply to RMS and MLP+skip. Shortening the
  plan fails admission.

  For the next reviewed native packet, add a generated-only diagnostic
  selector binding the exact hashes above the role boundary and rejecting
  live/checkpoint inputs. In two replicates of both phases, run the same
  RMS evaluator and terminate at one selected record per invocation; use
  its normal rescale/state checks, release other state and keys, and decode
  only that terminal record in the client. Keep matching fresh identity
  controls at the selected tower counts and finite full-slot metrics.
  Compare record 21 against the independently summed decoded squares,
  including across-feature spread within each lane; compare record 114
  against decoded record 113 times the exact packed gamma/mask. A large
  discrepancy already at 5 implicates entry/square/decode; growth at 21
  beyond propagated square and equal-state control errors implicates the
  reduction/rotations. Growth between 21 and 113 localizes to the
  downstream normalization operations; excess at 114, especially where
  the exact mask is zero, implicates the final multiply/rescale or REAL
  decode of the evaluated ciphertext. Independent encryptions/decodes
  require replicated comparisons, not a sample-by-sample noise subtraction.
  Keep thresholds, backend parameters, roles and resource limits fixed.
  The discriminator itself cannot qualify a fix; the unchanged composed
  gate must still pass every active row and all padding and MLP slots.

  **Measured stage errors, generated phase 0 / replicate 0.** At `1b7c597d`,
  the square-sum and gamma-mask invocations each returned four finite
  4,096-slot terminal arrays. Errors below are maximum absolute differences
  against each stage's clear reference.

  | Record | Evaluated | Fresh identity at same tower count |
  | --- | ---: | ---: |
  | 5: square | `6.417e-9` | `3.427e-9` |
  | 21: feature sum | `1.067e-5` | `3.231e-9` |
  | 113: pre-mask | `4.748e-6` | `3.560e-9` |
  | 114: gamma and mask | `7.631e-6` | `4.074e-9` |

  Summing decoded squares in clear differed from the ideal feature sum by
  at most `5.391e-8`; the encrypted feature sum differed from that decoded
  reference by `1.068e-5`. At record 114, decoded padding still had max/RMS
  error `4.480e-7` / `1.118e-7`, despite exact zero padding after applying
  the mask in clear. These independent encryptions localize error but do not
  isolate the contributions of rotation, rescale or decoding. Neither run
  qualifies composed RMSNorm. Both retired all processes with zero swap
  growth; peak sampled aggregate RSS was 3.33 and 3.55 GiB, respectively.
  Outputs and supervisor logs: `target/ckks-square-sum-phase0-rep0.ETdhu1Ir/`
  and `target/ckks-gamma-mask-phase0-rep0.SdWMYITu/`.

  **Matched record-21 reduction.** Record 21 reports per-lane feature
  spread and max/RMS of `y[f,l] - y[f+64,l]` across all 2,048 unique
  pairs, including padding, for evaluated and fresh identity replies.
  The generated-only `--comparison reduction` runs three serial role
  pairs. The first two independently encrypt the same pinned little-endian
  broadcast `clear_record_21 / 128` at 19 towers, level 35, degree 1 and
  nominal scale. The rotation arm runs the exact admitted records 6–21
  (seven adds and nine rotations, including the composed rotations);
  the doubling arm runs seven self-adds with no evaluation keys. Both
  target the same full-slot clear record 21. A third, fresh identity
  returns an encryption of that target at the same state. Compare the
  raw full-slot errors, within-lane spread and opposite-feature contrast
  to the clear target; do not subtract the identity floor. The fixture,
  full plan, phase, arm, and matched operand digest bind admission before
  key ingress, and only terminal ciphertexts cross the reply boundary.
  The client echoes this admission and its fresh evaluator challenge
  with the actual OpenFHE private-key tag. It sends evaluation keys or
  ciphertext only after the evaluator confirms a digest of that full
  transcript. The staged key reader compares the prebound tag on every
  header, including the first, before consuming any key payload bytes.

  After independent source review and approval of a freshly built probe,
  run this command for both phases and both replicates:

  ```sh
  python -m examples.benchmarks.openfhe_rms_stage_diagnostic \
    --openfhe-probe "$REVIEWED_PROBE" --comparison reduction --phase 0 --replicate 0
  ```

  Each command shares the 285 s deadline including retirement and report
  staging. The rotation arm retains the existing five rotation keys plus
  relin and rechecks the pinned 3 GiB scratch floor; the other pairs are
  keyless. Serial admission retains the existing 5,294,436,970 B peak
  estimate, 9,219,061,234 B launch floor, 8 GiB RSS cap and zero-swap gate.

  **Measured matched reduction, generated phase 0 / replicate 0.** All 29
  linked controls passed with the corrected fixture (`d868126a`) and the
  unchanged `98574a2b` probe. All three serial arms returned 4,096 finite
  slots at the matched state:

  | Arm | Full-slot max / RMS error | Padding max error | Opposite-feature contrast RMS |
  | --- | ---: | ---: | ---: |
  | Rotation | `3.741e-5` / `1.860e-6` | `2.453e-6` | `7.808e-7` |
  | Self-doubling | `2.915e-8` / `8.314e-9` | `2.915e-8` | `1.179e-8` |
  | Fresh identity | `3.285e-9` / `9.282e-10` | `3.285e-9` | `1.333e-9` |

  The remaining draws used the same frozen source and probe. Full-slot RMS
  errors against the clear reference:

  | Phase / replicate | Rotation | Self-doubling | Fresh identity |
  | --- | ---: | ---: | ---: |
  | 0 / 0 | `1.860e-6` | `8.314e-9` | `9.282e-10` |
  | 0 / 1 | `7.632e-7` | `8.281e-9` | `9.451e-10` |
  | 1 / 0 | `2.515e-6` | `8.390e-9` | `9.421e-10` |
  | 1 / 1 | `1.050e-6` | `8.416e-9` | `9.370e-10` |

  Across both phases and both replicates, rotation had 92–300× the
  full-slot RMS error of matched doubling at the same 128× gain.
  Maximum absolute padding error was `1.971e-6`–`5.719e-6` for rotation
  and at most `3.857e-8` for doubling. This implicates the rotation path
  across these generated draws, without isolating key-switch noise or
  qualifying composed RMSNorm. The first run including controls took
  48.96 s; the remaining draws took 35.26–35.69 s each. Peak sampled
  aggregate RSS stayed under 3.30 GiB, all processes retired, and swap
  did not grow. Outputs and supervisor logs:
  `target/ckks-reduction-d868126a.aDsKWEC1/` and
  `target/ckks-reduction-remaining.Zg2i7yjE/`.

  **Matched rotation order, four generated draws.** The
  `2a40bb7a` probe's `--comparison reduction-order` holds the key set,
  nine rotations, seven additions, and terminal state fixed. It reverses
  the seven rotate/add blocks while preserving the switches inside each
  block. Both orders sum all 128 features per lane. All 35 linked controls
  passed before the first encrypted comparison.

  | Phase / replicate | Forward full-slot RMS | Reverse full-slot RMS | Fresh identity full-slot RMS |
  | --- | ---: | ---: | ---: |
  | 0 / 0 | `9.431e-7` | `1.808e-6` | `9.345e-10` |
  | 0 / 1 | `1.385e-6` | `8.078e-7` | `9.322e-10` |
  | 1 / 0 | `1.036e-6` | `1.319e-6` | `9.286e-10` |
  | 1 / 1 | `7.611e-7` | `8.830e-7` | `9.057e-10` |

  Both orders had 840–1,935× the fresh identity RMS error. Maximum
  absolute padding error ranged from `2.115e-6` to `6.729e-6` across
  the two orders; fresh identity stayed below `4.085e-9`. Half the
  opposite-feature contrast isolates the antisymmetric error. It
  accounted for 25.5–31.9% of squared error in the forward arm and
  48.5–51.1% in the reverse arm, leaving substantial pair-common error.
  Forward had lower RMS in three draws and reverse in one; independent
  encryptions prevent attributing the difference to order or qualifying
  composed RMSNorm. The first run took 79.82 s including controls;
  the remaining draws took 62.32–63.74 s each. Peak sampled aggregate
  RSS was 3.32 GiB, all processes retired, and swap did not grow.
  Outputs and supervisor logs: `target/ckks-reduction-order-00.uctD67hR/`
  and `target/ckks-reduction-order-remaining.blm78r0q/`.

  **Matched 16× gain, four generated draws.** The `701eba50`
  probe's `--comparison reduction-gain` squares the generated residual
  before reducing it. It compares no gain, four self-additions before
  rotation, and the same four self-additions after rotation. All arms
  use the same rotation and relinearization keys, with 57 peak live
  towers and 19 output towers. All 46 linked controls passed.

  | Phase / replicate | Baseline RMS / padding max | Gain before rotation RMS / padding max | Gain after rotation RMS / padding max |
  | --- | ---: | ---: | ---: |
  | 0 / 0 | `1.468e-6` / `4.171e-6` | `1.027e-7` / `3.907e-7` | `6.445e-7` / `3.501e-6` |
  | 0 / 1 | `1.118e-6` / `4.780e-6` | `7.908e-8` / `2.594e-7` | `1.898e-6` / `6.770e-6` |
  | 1 / 0 | `1.228e-6` / `4.314e-6` | `1.196e-7` / `2.648e-7` | `1.470e-6` / `4.242e-6` |
  | 1 / 1 | `1.871e-6` / `5.263e-6` | `7.955e-8` / `1.560e-7` | `1.506e-6` / `4.652e-6` |

  Gain before rotation reduced normalized full-slot RMS error by
  10.3–23.5× versus baseline and 6.3–24.0× versus gain after rotation.
  Normalization happened after decryption for measurement. The arms used
  independent encryptions; this measures the reduction prefix only and
  does not qualify inverse RMS, padding after the gamma mask, or MLP.
  The first draw took 111.95 s including controls; the other draws took
  91.16–94.27 s each. Peak sampled aggregate RSS was 3.34 GiB, all
  processes retired, and swap did not grow. Outputs and supervisor logs:
  `target/ckks-reduction-gain-00.jeg17gp6/`,
  `target/ckks-reduction-gain-01.abjxs5wa/`,
  `target/ckks-reduction-gain-10.fnt3vuus/`, and
  `target/ckks-reduction-gain-11.8f7trfn6/`.

  **Composed encrypted RMSNorm → MLP, one generated draw per arm.**
  `examples/benchmarks/openfhe_post_mlp_gain.py` runs the no-gain,
  gain-before-rotation, and gain-after-rotation plans with a fresh role
  pair and keys per arm. The gain arms fold the reciprocal into the
  existing plaintext multiply before inverse RMS, with the same CKKS
  depth and key set. The linked probe from `f75b1706` passed 65 controls
  at `bbe69a37`; both legacy and pre-gain second-phase replay tests
  rejected a fresh encryption of the same plaintext without returning
  an output.

  | Arm | Worst RMS row relative L2 | Max RMS padding error | Max MLP absolute error | Failed RMS rows / padding phases / MLP phases | Measured time |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | No gain | `1.325e-6` | `7.810e-7` | `4.681e-7` | 8 / 2 / 0 | 70.44 s |
  | 16× before rotation | `7.997e-8` | `8.746e-8` | `8.143e-8` | 0 / 0 / 0 | 71.12 s |
  | 16× after rotation | `3.144e-7` | `6.517e-7` | `8.622e-8` | 8 / 2 / 0 | 71.17 s |

  All 16,384 terminal slots per arm were checked. Pre-rotation gain
  passed the `1e-7` RMS row and padding limits and the `5e-5` MLP limit.
  Worst RMS row error fell 16.56× versus no gain and 3.93× versus gain
  after rotation. Peak sampled aggregate RSS was 3.98 GiB or less; all
  runs retired cleanly with zero swap growth. Reports:
  `target/ckks-composed-gain-baseline.5f2r4a_m/accepted/`,
  `target/ckks-composed-gain-pre.mb7q3hgp/accepted/`, and
  `target/ckks-composed-gain-post.wngjv6a2/accepted/`.

  **Fresh-key repeats of pre-rotation gain.** Three additional draws
  used the same generated operands and plan, with fresh keys and
  independent encryptions. Combined with the original draw, three of
  four passed. The failing draw exceeded the `1e-7` RMS limit on the
  first row in each phase (`1.846e-7`, `1.636e-7`); padding and MLP
  passed on every draw.

  | Draw | Worst RMS row relative L2 | Max RMS padding error | Max MLP absolute error | Measured time |
  | --- | ---: | ---: | ---: | ---: |
  | Repeat 1 | `3.907e-8` | `5.271e-8` | `6.910e-8` | 71.22 s |
  | Repeat 2 | `2.815e-8` | `4.409e-8` | `6.446e-8` | 71.80 s |
  | Repeat 3 | `1.846e-7` | `5.947e-8` | `7.512e-8` | 71.67 s |

  Peak sampled aggregate RSS stayed below 4.20 GiB; all processes
  retired and swap did not grow. The candidate failed the unchanged
  tolerance even on this fixed fixture. No trained mixed-token domain
  or live continuation is qualified. Repeat reports:
  `target/ckks-composed-gain-pre.hor4q8b3/accepted/`,
  `target/ckks-composed-gain-pre.fqckxjz5/accepted/`, and
  `target/ckks-composed-gain-pre.e4e95vj3/accepted/`.

  **Generated 64× pre-rotation gain.** The linked `99d57bd0` probe passed
  all 77 generated controls. Its replay test rejected a fresh encryption
  of the same skip input without returning output. One encrypted draw on
  the two-phase fixture passed the unchanged limits:

  | Phase | Worst RMS row relative L2 | Max RMS padding error | Max MLP absolute error |
  | --- | ---: | ---: | ---: |
  | Prefill | `2.987e-8` | `2.103e-8` | `6.443e-8` |
  | Decode | `3.077e-8` | `1.594e-8` | `5.317e-8` |

  The local benchmark took 71.15 s (73.00 s supervised) and peaked at
  4.18 GiB sampled aggregate RSS under the supervisor. Swap did not grow,
  and all owned processes retired. This draw does not establish fresh-key
  repeatability or trained applicability.
  Reports: `target/ckks-composed-gain-pre64-test.ft4qkpmd/accepted/report.json`,
  `target/ckks-composed-gain-pre64-replay.0bp3l84a/accepted/report.json`, and
  `target/ckks-composed-gain-pre64.ankg4xd_/accepted/report.json`.

  **Generated 4/1/1 clear replay.** Commit `a28c85d1` exercises four
  prefill rows and two single-row decode phases at the same 128-feature
  width. Sparse and dense rows have exactly equal energy near the lower
  endpoint. Across 24,576 terminal slots, every inactive slot was exactly
  zero, worst RMS row relative L2 was `1.824e-8`, and worst MLP absolute
  error was `1.422e-7` against the independent float64 oracle. This
  exercises the phase geometry without checkpoint inputs or encrypted
  execution.

  The original evaluator kept each completed phase's 10-tower RMS and
  2-tower MLP ciphertexts until request EOF and final validation. A third
  RMS phase would require `193 + 2 × 12 = 217` live towers, above the
  cap of 207. Splitting into separate `4/1` and `1` requests would
  reduce the modeled peaks to 205 and 193 towers but lose request
  continuity.

  **Generated encrypted 4/1/1 with 64× pre-rotation gain.** The private
  reply spool in probe `2d4ad603` let the evaluator retire each 12-tower
  pair before the next phase: the resource quote stayed at 193 live
  towers per phase. Evaluator keys retired before reply commit. The
  linked controls passed for private reply handling, wrong-arm and
  changed-gain refusal, and phase-two replay of a fresh encryption of
  the same skip input without committing output.

  All four predeclared local draws passed, each with fresh keys and
  24,576 terminal slots checked across one uninterrupted request.
  Limits were `1e-7` for RMS row relative L2 and both padding maxima,
  and `5e-5` for MLP absolute error.

  | Draw | Worst RMS row relative L2 | Max padding error (RMS or MLP) | Max MLP absolute error | Child time | Peak sampled aggregate RSS |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | 1 | `4.115e-8` | `2.812e-8` | `1.636e-7` | 92.14 s | 3.67 GiB |
  | 2 | `6.117e-8` | `3.766e-8` | `1.833e-7` | 94.74 s | 3.72 GiB |
  | 3 | `3.190e-8` | `3.220e-8` | `1.579e-7` | 92.08 s | 3.65 GiB |
  | 4 | `6.167e-8` | `2.792e-8` | `1.930e-7` | 92.46 s | 3.66 GiB |

  All runs removed scratch, retired their owned processes, and had zero
  swap growth. This establishes generated-fixture repeatability and reply
  retirement across the three phases. Trained mixed-token bounds and
  trained execution remain unverified. Reusable experiment at `2d4ad603`:
  `examples/benchmarks/openfhe_post_mlp_gain.py`. Local probe build:
  `target/ckks-mixed-pre64-build.ty_4m5f_/accepted/report.json`.

  **Fixed-token CPU numeric/dense gate.** `examples/benchmarks/openfhe_fixed_tail.py`
  accepts six supplied residual rows and outward ideal enclosures, with
  phases `(prefix, active rows) = (4, 4), (5, 1), (6, 1)` and fixed tokens
  `9707, 11, 1495, 0, 198, 785`. It encloses `2‖r‖² + 256ε` for both
  the exact decimal and executable binary64 `ε = 1e-6`. With the fixed
  exact L2 radius `1/1000`, it checks `[1/128, 5/32]` and `|r_i| ≤ 1/16`
  including that allowance, and distinguishes ideal
  counterexamples, uniform-ball counterexamples, uncertainty overlap and
  a pass on the six supplied rows. This result is independent of the
  single-distractor screen, which covers only its screened family. The
  supplied ideal boxes and the upstream error allowance are premises;
  neither the fixed-token result nor a screen pass certifies arbitrary prefixes.

  The generated signed/asymmetric dense control reuses the packed 42-bit
  `20 → 10 → 9 → 4 → 3 → 2` replay and an independent dense float64
  RMS/SwiGLU oracle. Reduction gain 64 is internal to the numerics and
  leaves the energy interval unchanged. All 24,576 terminal slots were
  checked: worst RMS row relative L2 `1.710e-8`, worst MLP absolute error
  `2.008e-8`, inactive slots exactly zero. Limits remain `1e-7` for
  RMS/padding and `5e-5` for MLP, with finite inputs, zero operand
  padding, ideal gate `±3`, packed gate `±1`, serialized dense
  coefficients `±2` and RMS coefficients `±5`. Run the generated
  controls from the repo root:

  ```sh
  PYTHONPATH="$PWD/python:$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    "$PYTHON" -m pytest -q tests/test_openfhe_fixed_tail.py
  ```

  The private-reply quote from `2d4ad603` reconstructs **193 live towers**
  and **5,362,394,200 B** modeled peak. The provisional **195 live towers**
  is the phase ceiling; **5,493,466,200 B** adds a provisional, unowned
  100 MiB before the existing 25% margin. Reconcile that increment by
  owner before using it for admission. Neither figure is an observed
  trained peak. These estimates do not replace existing host, scratch,
  deadline or custody checks.

  There is no checkpoint or encrypted entry point in this slice. Before
  a trained CPU plan result can pass, independently review and bind the
  six residual enclosures to the verified `49b2a986` descriptor/slice
  loader under the existing shared resource scope: layer 0, full
  896-channel input RMS, Q0/Q1 with KV0, absolute RoPE and exact causal
  softmax, leading 128 O/skip/post-gamma and 128-square gate/up/down.
  Compare the upstream residuals with an independent high-precision
  reference, verify the score/input ranges, and prove the separate
  upstream `0.001` L2 bound. Keep the fixed 20-tower profile separate
  from the refused legacy 19-tower plan. Freeze exact operands,
  coefficients and phase geometry before the authenticated plan handoff.
  A later encrypted run separately needs a reviewed trained-operand
  probe with the private reply spool, fresh exclusive resource admission
  for the full owner/copy/spool quote, verified source/build/link
  identity and custody, and complete full-slot encrypted parity.
  NEXUS head/feedback, THOR refresh and CacheMir KV qualification remain
  separate.

  Staging and native evaluation are sequential and use separate workload
  quotes. A generated clear fixture with the exact geometry and packed
  plan (106,108,308 B) measured 632,799,232 B maximum RSS using
  `/usr/bin/time -l` with one BLAS/OMP thread and a fresh Python process
  calling `continuation_fixture()`. Add 32 MiB for bounded checkpoint reads,
  header and sliced tensor conversion, then 25% margin: **832,942,080 B
  process estimate**. Charge the entire shard and bounded config separately
  as possible page cache (988,114,208 B). With a 1 GiB host reserve,
  plan-only launch requires **2,894,798,112 B** available.

  Live execution uses the larger of the staged-key analytic process basis
  before margin (5,903,887,144 B, including role contexts, keys, live
  ciphertexts, scratch and plan copies) and the matched generated sampled
  process peak (5,573,672,960 B). Add the 32 MiB staging allowance for
  retained driver allocations, then 25% margin: **7,421,801,970 B process
  estimate**. Add the same checkpoint cache charge, 64 MiB OpenFHE spool
  cache allowance and 1 GiB host reserve: **9,550,766,866 B** available at
  live launch, above the existing generated launch floor. Require 3 GiB
  free scratch for the spool and plan copy. Only the 43-bit, one-evaluator-
  thread trained slice is priced. Launch admission uses the frozen scalar
  basis. The launcher builds the packed quote under the active scope,
  checks its subtotal against that basis, and samples resources again
  before staging the checkpoint.

  Both quotes retain the shared `ExecutionResourceScope`, normal pressure,
  zero swap growth and the **8 GiB sampled aggregate RSS cap** from before
  checkpoint access through final acceptance. The **1 GiB ongoing reserve**
  reuses the refresh control's reserve for both staging and execution;
  it is remaining free-plus-inactive memory after resident processes, with
  growth, swap and pressure checked separately. Both roles are registered
  before fixture delivery. The CLI serializes success JSON privately after
  role retirement, then writes it only after the final observation and
  custody handoff. These
  are estimates, not trained peaks. A trained run still requires a separate
  authorized exclusive slot. Recheck exact source/import,
  native/link identity, process inventory and scratch; reuse the pinned
  probe if matched. Require the same custody, tower and full-slot parity
  checks; stop on refusal or fault.

  Budget tens of minutes for the first trained control: roughly
  25–45 minutes is a planning range, not a measured bound. The generated
  baseline was 16 minutes; the older dense two-head attention-only
  control took 10.7 minutes serial on the smaller 36-tower profile.
  Dense checkpoint diagonals remove the sparse fixture's zero-diagonal
  skips in QKV, O and the three MLP projections. The generated 1,800 s
  deadline may expire; agree on the trained deadline and outer slot
  separately. This still leaves full 14-Q/2-KV heads, 896-wide residual
  and 4,864-wide MLP, all 24 layers and live cross-layer depth recovery,
  real token input/output with logits and token selection/feedback, and
  request-length KV lifecycle and end-to-end parity. THOR, NEXUS and
  CacheMir still need their separate operator and custody qualification.

  **Checkpoint plan gate (before reserving a long native slot).** From
  the frozen continuation checkout with the same offline interpreter:

  ```sh
  PYTHONPATH="$PWD/python" PYTHONDONTWRITEBYTECODE=1 UV_OFFLINE=1 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PYTHON" -u \
    -m examples.benchmarks.openfhe_ckks_continuation \
    --checkpoint-plan-only --checkpoint "$LOCAL_SNAPSHOT"
  ```

  Uses the same trained resource owner, descriptor verification, range
  checks, packed-plan byte limit and finite oracle as the live command.
  Publishes only sizes/ranges after final monitoring; no probe, scratch
  spool, ciphertext or keygen. A pass admits a plan, not an encrypted
  result. The live command above must re-admit the same inputs with
  `--checkpoint "$LOCAL_SNAPSHOT" --timeout 2700` (replace `1800`),
  a separate exclusive slot and matching probe/link fingerprints. Stop
  on any gate refusal. This is shared arithmetic evidence; it does not
  implement any method's complete token-feedback contract.

  **Separate trained feedback evidence (local SEAL).** The pinned
  Qwen2.5-0.5B prompt `The quick brown fox` ran four input tokens and
  two selected output tokens (`[34208, 916]`, matching FP32), with one
  protected layer-0 query/KV head and 256 prefill + 64 decode context
  lanes checked. The client opened only the protected head's context
  for the otherwise clear Qwen harness. No protected MLP, encrypted
  token selection, or private feedback claim.

  | Method | Local artifact under `target/qwen-resource-runs/` | Method-specific evidence or next gate |
  | --- | --- | --- |
  | THOR | `thor-seal.json` | Square-polynomial normalization; max CKKS-vs-recipe error `6.687e-6` rounded up. Relative K and V supplied again for decode. Next common encrypted continuation uses the OpenFHE plan gate above; independently needs THOR-specific layout/normalization, projection and cross-layer qualification. |
  | CacheMir | `cachemir-seal.json` | Same normalization, evaluator-resident encrypted K/V with first-key shift and append-only decode input; 14 remaining levels per K/V head after both phases; max CKKS-vs-recipe error `6.709e-6` rounded up. Next common encrypted continuation uses the same plan gate, with resident K/V verified separately from CacheMir's level DAG, refresh and server-weight custody. |
  | NEXUS | No trained SEAL feedback artifact recorded | Distinct repeated-squaring operator already selectable. Requires its own admitted trained feedback run, range/oracle checks and role retirement; no THOR or CacheMir credit. |

  **NEXUS SEAL preflight.** The single `1cc6be7d` attempt passed exclusivity,
  linked-library, role, quote and scratch checks, then exited 1 with
  `NEXUS post-import admission refused` in preliminary host sampling.
  The refusing predicate and its measurements were not logged. No trained
  controller, checkpoint access, evaluator, role lease, scratch directory or
  report followed; the slot was released without retry.
  The one revised `76355df8` attempt exited 1 at preliminary sample 1,
  `reason=available`: 10,507,190,272 B available versus 11,272,057,760 B
  required (764,867,488 B short); pressure normal, swap-used delta 0 B,
  swapout delta 0 pages. No trained controller, checkpoint access, evaluator
  or report; slot released. Retained evidence:
  `target/qwen-resource-runs/nexus-seal-76355df8-attempt.log`.
  A later `76355df8` attempt passed admission and loaded all 290 tensors,
  but stopped before evaluator launch with a stale monitor observation.
  A checkpoint-free run measured a 1.23 s GIL hold in Galois key
  serialization, longer than the 0.5 s observation limit. Revision
  `2616db6b` runs the client in a supervised process so native calls
  cannot block the supervisor's monitor. The supervisor owns both child
  processes and retains the original admission and observation limits.

  Freeze the benchmark and `python/pllm` imports, plus the offline
  interpreter and its installed packages. The supervisor and client
  worker import from the checkout; the evaluator uses `python -I` and loads the
  installed `pllm.runtime.ckks_provider`. Its pinned SHA-256 is
  `8373cfce75cf9ff47cb01ab2f59220952e40cbdac7425c36f156a6eb3e39efb4`;
  its evaluator code and wire protocol match the checkout (ownership
  changes are supervisor/client-only). Verify the installed CKKS arithmetic,
  framing and SEAL helper Python modules against the checkout. Verify these
  local binaries and their `otool -L` identities before a serialized run:

  | Installed artifact | SHA-256 |
  | --- | --- |
  | `_sealapi_cpp.cpython-313-darwin.so` | `218c23e6ce1291f5ef91f5db35be19fe6dbe901132366732acdb8895bde51b14` |
  | `pllm/_native.abi3.so` | `3c85c3f22afbc3dc6734fc771b0a0fc781d38eb5e61badeefb3295d59a00659f` |

  **NEXUS workload quote.** The matched `thor-seal.log` and
  `cachemir-seal.log` record `/usr/bin/time -l` maximum RSS of 4,551,180,288 B
  and 5,194,514,432 B, respectively. Use the higher reading as controller
  basis; it is not a simultaneous role-tree peak. The same one-head SEAL
  geometry (degree 32,768, 16 limbs, 3 rotation keys and relinearization)
  charges one evaluator key set (511,980,032 B), the larger of receive
  frame overlap or 32 live ciphertext frames (755,376,128 B), and the
  native layout's 288 MiB runtime/context/RNS allowance. Applying 25%
  margin gives **8,454,825,600 B estimated process RSS**. Add the full
  checkpoint/config cache allowance, two temporary largest-frame copies
  (755,376,128 B, also required free on scratch disk), and 1 GiB ongoing
  reserve: **11,272,057,760 B** available at launch. The ongoing reserve
  covers the bounded receive workspace between samples, with a separate
  pressure, zero-swap and 8 GiB sampled aggregate check. This estimate
  was set from geometry and matched workloads before measuring NEXUS.

  Verify no concurrent qualification process, a new output path, normal
  Darwin pressure and stable swap-used/Swapouts. The launcher rechecks
  the full launch floor after the client worker imports SEAL, Torch,
  Transformers, Qwen modeling and reader imports, immediately before the
  first checkpoint inventory. It rechecks admission at evaluator launch and monitors
  through evaluator retirement and final acceptance. Use the same local SEAL measurement
  (`/usr/bin/time -l`);
  allow 180 seconds plus cleanup in the serialized slot. THOR and CacheMir
  measured 12.83 s and 11.69 s locally.
  This arm uses no OpenFHE probe or key spool.

  Run the following single fail-closed shell block only on serial handoff,
  after the process and linked-library checks above. Keep both environments
  frozen through retirement. The two origin checks use the same import
  modes as the client worker and isolated evaluator; neither starts the evaluator.

  ```sh
  (
  set -eu
  ROOT=/Users/blairhudson/workspace/pllm
  PYTHON="$ROOT/.venv/bin/python"
  SITE="$ROOT/.venv/lib/python3.13/site-packages"
  cd "$ROOT/target/qwen-resource-runs/nexus-supervised-worker"
  test "$(git rev-parse HEAD)" = 2616db6b0cb5f7f542563eb3dd8be5a5737274f2
  test -z "$(git status --porcelain --untracked-files=all)"
  test "$(shasum -a 256 "$PYTHON" | cut -d' ' -f1)" = 7710b0490e6af648676d7ad163fa1d54bffb75d8505162609a1c3c9b76e1929d
  export PYTHONPATH="$PWD/python" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 UV_OFFLINE=1
  role_check=$(cat examples/benchmarks/nexus_seal_role_check.py)
  "$PYTHON" -B -X pycache_prefix=/dev/null -c "$role_check" controller "$SITE"
  "$PYTHON" -I -B -X pycache_prefix=/dev/null -c "$role_check" evaluator "$SITE"
  "$PYTHON" -B -X pycache_prefix=/dev/null -m examples.benchmarks.nexus_seal_preflight
  SNAPSHOT="$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"
  NEW_REPORT="$ROOT/target/qwen-resource-runs/nexus-seal-2616db6b.json"
  /usr/bin/time -l "$PYTHON" -B -X pycache_prefix=/dev/null -u -m examples.benchmarks.qwen_thor_diagonal_attention \
     --nexus-softmax --checkpoint "$SNAPSHOT" --output "$NEW_REPORT"
  )
  ```

  Freeze the pinned local snapshot for this run. Reuse the bounded config
  and shard digest verification above; the Hugging Face load reopens the
  verified local shard, with identity checked again before role launch.
  Use the pinned literal prompt IDs `[785, 3974, 13876, 38835]` and compare
  both live selected IDs against a separate all-FP32 pass and `[34208,916]`.
  Require both phases, 320 checked lanes,
  repeated-squaring range and reciprocal admission, CKKS error at most
  `5e-5`, approximation error at most `1e-4`, clean evaluator exit, and
  report publication only after final monitor acceptance.

  **Trained NEXUS SEAL result (`2616db6b`, local).** The one-head 4+2
  Qwen2.5-0.5B-Instruct run matched both FP32 token IDs `[34208, 916]`.
  Across all 320 context lanes, maximum CKKS-vs-recipe error was `4.96e-6`
  and maximum approximation error against FP32 was `6.85e-5`. The run
  took 12.78 s wall time and sent 560,248,500 framed bytes, including
  511,980,352 setup bytes. Sampled aggregate RSS peaked at 7.34 GiB;
  swap-used and Swapouts growth were zero. Both roles retired, scratch was
  removed, and the final monitor gates passed before report publication.
  Local outputs: `target/qwen-resource-runs/nexus-seal-2616db6b.json`
  and `target/qwen-resource-runs/nexus-seal-2616db6b.log`.
  This path does not qualify NEXUS's two-key
  coefficient packing, encrypted Argmax, or persistent state.

  In the earlier 36-tower attention-only control, an OpenMP build
  held the checkpoint, packed schedule, and admission
  limits fixed. On the same binary, the two-head control took
  643.93 s at one thread and 305.86 s at four threads (2.11× speedup).
  Both passed all 12,288 slots with worst error below `8.90e-8` and
  zero swap growth. The full 14-head four-thread run took 891.08 s
  locally, 45.5% less time than the earlier 1,636.21 s serial build
  (which used a different compiler build). All 86,016 slots passed
  with worst error `3.63e-7`, 5.30 GiB sampled aggregate peak RSS,
  and zero swap or swapout growth. Upload and download were unchanged.
  Each decode phase still took about 4.9 minutes: roughly 1.5 minutes
  in RMSNorm/QKV and 3.4 minutes in repacking, attention, and projection.

  In the evaluator's [CtS transform](
 https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/scheme/ckksrns/ckksrns-fhe.cpp#L2597-L2656),
 price the raised input and transform clone separately. With four hoisted
 rotations, two digits and the Horner outer, inner and current product,
 the visible accumulation buffers use up to `4×24 + 16×(24+9)` native
 limbs (312 MiB), excluding the original two-tower input and callee
 scratch. Giant rotations additionally invoke basis reduction and digit
 reconstruction while the hoisted rotations live. The [Chebyshev phase](
 https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/scheme/ckksrns/ckksrns-advancedshe.cpp#L722-L814)
 retains 11 distinct two-component power ciphertexts (`k=7`, `m=4`,
 `T2[0]` aliases `T.back()`) plus recursive evaluation and relinearization
  scratch. The 312 MiB subtotal prices the two-digit baseline; for the
  five-digit precision profile the same scope is
  `4×24 + (4×5+8)×(24+5)` limbs (454 MiB). The Chebyshev power buffers
  do not overlap the CtS hoist, but raised input
 and transforms stay live. These are buffer counts for specific source
 scopes; they do not bound allocator retention or whole-process peak.

 Complex-slot qualification remains separate. The pinned sparse
[CtS-first path](
https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/scheme/ckksrns/ckksrns-fhe.cpp#L1004-L1075)
uses a single conjugate sum/polynomial path. The [StC-first complex path](
https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/scheme/ckksrns/ckksrns-fhe.cpp#L1360-L1420)
explicitly carries two components, and [admission requires five entry towers](
https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/scheme/ckksrns/ckksrns-fhe.cpp#L1247-L1259)
at `(3,3)` and noise-scale degree one. The two-tower real fixture and its
memory quote cannot qualify that path or ROSETTA's scheme conversion.

#### Interchangeable HE backends

Choose the backend and versioned numeric profile when admitting an HE
session. The experiment owns the operator recipe, logical packing, input
range, output error budget, and required capabilities; the adapter supplies
the profile's exact parameters, cost and level/scale rules, key and wire
formats, and evaluator implementation. Bind the choice into the session and
reject unsupported capabilities before setup or key import. The client owns
decryption; an evaluator only receives public evaluation material.

Reuse the [CKKS arithmetic boundary](../../python/pllm/runtime/ckks_reference.py)
and [client/evaluator split](../../python/pllm/runtime/ckks_provider.py).
The [first portability slice](../../examples/benchmarks/qwen_ckks_backend_residual.py)
uses the same generated residual, slot packing, and dense oracle across
adapters. Both SEAL 4.3.3 and OpenFHE 1.6.1 met the `5×10⁻⁵` absolute
tolerance across all 4096 slots per phase, including repeats and padding
(prefill four, decode one) in one session per backend. Representative
maximum errors across phases were `1.32×10⁻⁸` and `1.71×10⁻⁷`, respectively.
Both consume one level on
the encrypted dense projection fixture, switch the residual down, and open
only the sum. A refresh requirement refuses both shallow profiles before
session setup. This is local residual-add evidence; the projection fixture
is computed in the clear and OpenFHE's evaluator runs inside the local probe.

Expose only the public slot layout, admitted level/scale state, and
arithmetic the experiment needs. The shared NEXUS recipe takes an explicit
public correction for repeated squaring. SEAL derives it from its dropped
primes to compensate for normalization to `2^40`; OpenFHE uses its native
level-dependent scales and a unit correction.

Keep SEAL available for existing shallow CKKS experiments. Qualify
OpenFHE refresh and scheme conversion as separate optional capabilities;
a schedule requiring refresh must use a qualified refresh backend for its
encrypted region. Keys, ciphertexts, and resident encrypted KV stay with
their originating backend and context. Moving live encrypted state to
another backend would require a separately qualified conversion.

## 2. Requirements used for qualification

The contracts' §§3, 8.2 and G1 require explicit scheme/key/layout/scale/level identity, ciphertext-only server evaluation, client-held secret keys, and a complete parameter/evaluation-key graph. A library name or a successful plaintext approximation cannot satisfy those gates.

| Required capability | Exact qualification boundary |
| --- | --- |
| CKKS refresh | Actual encrypted refresh with legal entry scale/range and restored usable capacity; public evaluation material only. Modulus raising alone is insufficient. |
| Representation and kernels | Explicit physical slots/coefficients, rotations/conjugation, scale and modulus control; NEXUS coefficient/dual-key operations; THOR deferred rescale/relinearization and complex packing. |
| Source parameter class | Degree 65536 and 32768 standard complex slots. NEXUS: roughly 1763 modulus bits, scale 50 bits, total depth 35/bootstrap depth 14. CacheMir/ROSETTA: 13 usable levels, bootstrap depth 15, approximate 53/41-bit prime sizes, weight-192 sparse secret with encapsulation. THOR's 30 Q + 4 P chain (1759 total bits) is recovered from an artifact, not bound to a qualified evaluated run; see §1.1. Rounded sizes are not exact primes or security evidence. |
| ROSETTA conversion | StC → 65536-to-2048 ring conversion → RLWE plus LWE extraction/key switching → encrypted segmented lookup → reverse ring conversion → ModRaise + CtS + EvalMod. LWE dimension 1024 does not follow from extracting a degree-2048 rank-one GLWE. |
| ROSETTA selection | Blind rotation of coefficients containing encrypted `a*x+b`, not merely a fixed public LUT. Four segments require 3 HomComp calls, 5 plaintext–ciphertext multiplications, 6 blind rotations and 5 traces, excluding conversion and HomComp's internal PBS. |
| CPU and provenance | Native ARM64/macOS path, pinned code/license/toolchain, explicit key/scratch residency. Published upstream performance is not a PLLM measurement. |
| Independence and maturity | Reuse general-purpose cryptographic primitives only. PLLM independently implements method packing, kernels, numerical composition, lookup, placement and state. A new library's feature list does not by itself establish the required maturity. |

## 3. Current candidate matrix

“Present” means inspected source/API implements the primitive; it does **not** mean a build, security audit, parameter validation or local execution passed. Full immutable commits and selected file hashes are in the manifest.

| Candidate and inspected identity | Native Rust? / license | CKKS and refresh | Raw conversion / encrypted accumulator | Apple-M evidence and disposition |
| --- | --- | --- | --- | --- |
| **Poulpy v0.9.0**, release 8 Oct 2026; `ca3532570ff62b96599a74f7adb85de7726b0446` | Yes, scheme code and portable/ARM backends; Apache-2.0 | Present: standard CKKS, CtS/StC, EvalMod, C2S-first/S2C-first bootstrap, sparse encapsulation. **Torus widths, not selectable RNS chains.** | GLWE/LWE extraction and switching; keyed ring fold/unfold. Encrypted GLWE rotation exists with **GGSW-encrypted index bits**; ordinary LWE/LUT entry point initializes a public accumulator. Complete ROSETTA bridge unqualified. | Explicit AArch64 NEON and portable Rust backends; macOS ARM CI and upstream Apple-M release measurements. Best native CKKS candidate, conditional on maturity and representation approval. [P1–P12] |
| **TFHE-rs v1.8.1**, release 17 Sep 2026; `187fc0b95ab35352422deec6c027d0bd8743b6db` | Yes for CPU TFHE; BSD-3-Clause-Clear, with separate patent-policy statement | TFHE Boolean/integer/PBS implementation; no CKKS scheme in the inspected public module inventory | Present: GLWE/LWE entities, sample extraction, LWE key switching, and `blind_rotate_assign` preserving an encrypted accumulator. No qualified CKKS/RNS bridge. | Native `m1mac` CI builds/tests core crypto. Strong auxiliary primitive candidate, not a complete CKKS backend. [T1–T6] |
| **fhe.rs**, default-branch snapshot 16 Oct 2026; `98a087f1bf5f7fa95196ebe16b0e1b0eeb632442` | Native Rust; MIT | Current checkout declares `fhe` **0.2.0**, but registry latest observed is **0.1.1**. README and exported modules implement RNS-BFV/experimental multiparty BFV, not CKKS bootstrap. | BFV/RNS substrate does not establish the requested TFHE/CKKS bridge | Inspected CI is Ubuntu; no Apple-M qualification established here. Experimental/unaudited per its README. Not the requested CKKS dependency. [F1–F3] |
| **Fheanor 0.11.9**, `2ba00539204cc03816dd258b57fad94904f54d41` | Rust toolkit; MIT declared in README/Cargo; optional foreign Intel HEXL acceleration | BFV, BGV, CLPX; bootstrap for **BFV/BGV**, not evidence of CKKS bootstrap | Useful ring/gadget/RNS building blocks; no qualified requested hybrid pipeline | Research/alpha, single-threaded per README; Apple-M support not established by inspected evidence. Does not meet this full-backend/maturity gate. [H1–H2] |
| **FairMath OpenFHE-rs 0.3.2**, `a60b38a101e9cccbada7629245c6a79a4c65741e` | **Rust wrapper over C++**, BSD-2-Clause | Wrapper exposes `EvalBootstrap`, `EvalCKKStoFHEW`, `EvalFHEWtoCKKS` | Its inspected bindings do not expose the raw accumulator API discussed below | WIP wrapper; C++/CXX/OpenMP integration and exact upstream-version compatibility require qualification. Not native Rust. [O1–O3] |
| **OpenFHE v1.6.1**, release 9 Oct 2026; `b59e1f291965f14fbee5172cd83a20f5b856204f` | **C++**, BSD-2-Clause | Standard complex-slot RNS-CKKS and implemented ciphertext-only bootstrap; source-profile refresh/error UNRUN. CKKS↔FHEW/TFHE and vectorized functional-bootstrap paths present. | Public CGGI `EvalAcc(..., RLWECiphertext& acc, ...)` is concrete encrypted-accumulator evidence. Still no demonstrated ROSETTA round trip at its source parameters. | Upstream macOS documentation, not local Apple-M validation. Bounded dependency/Rust FFI prototyping and separately reviewed resource-admitted primitive qualification permitted (§1.3); historical candidate-only decision in §1.1. [O4–O13] |
| **Sunscreen `seal_fhe` 0.8.1**, `f8ee4a0dc32418f2acd9e176c6f0af73cdf68d40` | **Rust SEAL wrapper**, AGPL-3.0-only for this crate | Inspected crate explicitly says CKKS is unsupported and exports BFV evaluator/encoders | No requested refresh/conversion evidence | A Rust API does not make SEAL native Rust. Not suitable for this slice. Its pinned SEAL submodule is `8426f35e35a67d382fa76451e2d8ff2940098bed`, not current SEAL. [S1–S2] |
| **LIT Protocol `openfhe-rs` 0.1.0**, `b0b901d0a1f6afb59387e778cbbc6c2fbb483fc9` | Separately named Rust port; Cargo declares Apache-2.0 OR MIT | No complete CKKS capability qualified here | Not confused with FairMath's wrapper | Current README says **archived, no longer maintained, educational/reference only**. Reject as the mature dependency candidate without asserting it contains no useful code. [L1–L2] |

For an additional current check, Microsoft **SEAL v4.7.0**, released 14 Oct 2026, resolves to `79ad62fb50fb59880c7b717275c82fe497634639` (MIT, C++). Its inspected public `Evaluator` header exposes multiply/relinearize/mod-switch/rescale operations, with no bootstrap entry point. This review did not find a bootstrap route in that public API; no claim about every extension/fork follows. Wrapping SEAL does not supply missing primitives automatically. [S3–S4]

## 4. Poulpy: substantial current capability, material representation difference

### 4.1 Real encrypted refresh is implemented

The pinned [`CKKSBootstrappingOps` API][P2], lines 85–150, provides `ckks_mod_up_into`, `ckks_bootstrap_mod_up`, and `ckks_bootstrap(ct_out, ct_in, ctx, keys, scratch)`. The evaluator takes a compiled context and evaluation keys, not a decryptor/secret key. Its [`reference/bootstrapping.rs` body][P3], lines 429–523:

* validates rank-one ciphertexts and consistency between the sparse-encapsulation recipe and key bundle;
* dispatches S2C-first separately;
* calls encapsulated modulus raising, encrypted coefficient-to-slot conversion, EvalMod on the real/imaginary halves, then encrypted slot-to-coefficient conversion for C2S-first.

The [bootstrap documentation][P4], lines 10–28 and 53–65, explicitly publishes both stage orders and dense→sparse→dense switching. Lines 177–180 and 229–231 distinguish the plan, prepared context and validation. This is implemented bootstrap composition, not just a roadmap bullet or “increase ciphertext modulus” placeholder. Static inspection does not establish its error/security behavior for PLLM's profiles.

The [evaluation-key types][P-key-bundle], lines 53–180, expose rotation, tensor and optional encapsulation keys as an unprepared `BootstrappingKeySet`, plus a secret-free `prepare` step and `BootstrappingKeys` evaluator view. This supports a public-evaluation-material boundary. It does not establish a bounded, authenticated PLLM import format or demonstrate that an evaluator can load the entire required bundle within the proposed memory cap.

The default standard-ring degree-65536 presets are particularly useful qualification fixtures:

| Preset | Input scale | Input / output / bootstrap width | Net usable capacity | Published precision description |
| --- | --- | --- | --- | --- |
| `n16_d35_k600_p19_c2s` | `2^35` | 40 / 600 / 1427 bits | 560 bits, described as sixteen 35-bit levels | 19-bit minimum measured on the reference vector |
| `n16_d35_k720_p19_s2c` | `2^35` | 160 / 720 / 1382 bits | 560 bits; initial StC consumes part of the input width | Same qualification |

These are **library profiles**, not NEXUS/THOR/CacheMir/ROSETTA parameter matches. Both use dense-secret weight 1024 and sparse-encapsulation weight 32. The documentation explicitly limits the advertised precision to a measured reference vector and says the associated precision test is registered as ignored; do not turn “19 bits” into a universal bound or assume routine CI executed that test. See [P4 lines 248–269][P4]. All source prime/key/security fields remain to be resolved independently.

### 4.2 Level, scale, layout and deferred arithmetic

[P1 lines 176–194][P1] and [P5 lines 79–120][P5] explicitly distinguish Poulpy from RNS. Ciphertexts carry `log_delta`, `log_sparsity`, slot kind, and a GLWE width `k`; remaining `log_budget` is derived from `k - log_delta`. ModUp raises `2^k_small` to `2^k_large`. Bit shifts and selected output widths control capacity; there is no equivalent promise to import an arbitrary ordered list of the papers' RNS primes.

The `NTT4x30Neon` backend uses four arithmetic CRT primes internally. **Those are convolution-backend primes, not the ciphertext's source RNS modulus chain.** Choosing this backend does not remove the torus/RNS difference. [P10 lines 67–91][P10]

Explicit homomorphic DFT, rotation, conjugation, polynomial and linear-transformation APIs are present. Standard CKKS supports complex slots; the newer conjugate-invariant ring does not directly implement DFT/EvalMod/bootstrap and uses explicit standard-ring maps instead. Preserve the source standard ring and its `R/2` slots; `N` real CI slots are not a free source-compatible capacity increase. [P5 lines 343–370, 422–447][P5]

At the high level, multiplication performs tensor-key switching and preserves its documented precision while consuming budget. [P6 lines 18–90, 128–158][P6] Core separately exposes `glwe_tensor_apply(..., cnv_offset, ...)` and `glwe_tensor_relinearize(...)`. [P7 lines 152–208][P7] Thus deferred composition has lower-level building blocks, but THOR's lazy-rescale/lazy-relinearization operation trace is **not** established by calling the fused CKKS multiply. PLLM would need its own typed wrapper, intermediate-width accounting and proof of the approved schedule.

### 4.3 Raw ring/LWE operations and the accumulator distinction

Core exposes `LWESampleExtract`, `LWEFromGLWE`, `GLWEFromLWE`, and LWE/GLWE key switching. [P8] `CKKSFoldOps` and `RingSwitchKeysLayout::generate` implement keyed embedding/packing and inverse splitting across related ring degrees, including explicit input/bootstrap secret relationships. [P9] This is useful conversion infrastructure; it does not prove that a degree-65536 coefficient ciphertext can be fed through the exact degree-2048/1024-dimensional ROSETTA graph and recovered with the required scales and noise.

Two different blind-rotation interfaces must be distinguished:

1. **`BlindRotationExecute::blind_rotation_execute(res, lwe, lut, brk, scratch)` takes `LookupTable`.** In the standard reference path, lines 845–861 copy the destination and then zero that temporary and initialize it from `lut.data[0]`. Passing an encrypted accumulator in `res` does not preserve it. [P11]
2. **`GLWEBlindRotation::glwe_blind_rotation(res, a, encrypted_bits, ...)` really accepts encrypted `a`.** The declared operation is `a * X^(±k)` using GGSW-encrypted bits of `k`. Its reference implementation copies the encrypted source, rotates both ciphertext components and performs successive CMux operations. [P12] This positively establishes encrypted-accumulator selection capability, with a **different index interface**. It does not establish the LWE-phase route or make conversion of an extracted scalar into those bits free. The reference also clears noise metadata with `res.set_noise(None)`; an application error bound cannot be inferred from retained metadata after this operation.

For ROSETTA, independently derive and charge either an LWE-driven encrypted-accumulator composition using generic external products/rotations or a justified bit-index construction. Switching to a different construction requires recording the algorithm/cost deviation. Generic functional bootstrap, PaCo, SHIP or public-LUT evaluation cannot silently replace the paper's segmented encrypted-affine algorithm.

An additional algebraic blocker follows from the representation: **division by `R=2^r` is not multiplication by a modular inverse in `Z/(2^k)`**. A torus trace/recovery port needs a justified shift/lift/scaling construction and its capacity/noise budget; it cannot simply reuse the contracts' odd-prime modular-division reasoning. Likewise, “53-bit modulus” does not identify a modulus or a cross-library encoding.

The README still lists higher-level scheme switching as work above the implemented primitives. [P5 lines 404–420][P5] The common torus plaintext space and available ring maps are encouraging, but no end-to-end source-compatible bridge has been verified here.

### 4.4 Apple silicon and maturity

Poulpy's ARM crate targets AArch64/Apple Silicon with `FFT64Neon`, `NTT4x30Neon` and optional Rayon variants; portable scalar Rust is also available. [P10] The pinned workflow includes Apple Silicon Quad/encoding tests and a separate native AArch64 NEON job. [P13] The [v0.9.0 release][P-release] reports CKKS bootstrap measurements on an Apple M5 Pro. Those are upstream claims, not results from this Mac and not evidence for a source-model workload.

The CKKS crate requires **nightly Rust**, pinned to **`nightly-2026-05-14`**; its portable `Quad` uses unstable `f128`. Optional `libquadmath` changes routing on supported platforms; macOS uses portable setup math. [P5 lines 22–49][P5], [P14] This is native Rust cryptography rather than SEAL/OpenFHE FFI, but its toolchain and resolved math dependencies must be pinned for reproducible setup. The root README's deterministic-encoding claim and the CKKS README's warning about last-bit backend differences are not perfectly aligned; use the actual pinned tests/source and independent cross-backend checks before asserting byte-identical encoding.

Maturity evidence includes released general-purpose crates, named maintainers, explicit primitive contracts, an independent scalar oracle, backend parity suites and an ARM path. [P1] These are stronger than an unsupported proof-of-concept label. They still do not establish an independent security audit or reliability at the requested parameter/key graph. The review did not establish such an audit and does not assert none exists. Its [security policy][P15] claims IND-CPA with appropriate parameters and explicitly does not guarantee circuit privacy. **The user's mature-dependency condition remains an admission gate, not something waived by this recommendation.**

## 5. TFHE-rs: encrypted accumulators are available at core level

At the current stable pin, [`fft64_pbs.rs` lines 186–248][T2] exposes:

```rust
pub fn blind_rotate_assign<OutputScalar, OutputCont, KeyCont>(
    msed_input: &impl ModulusSwitchedLweCiphertext<usize>,
    lut: &mut GlweCiphertext<OutputCont>,
    fourier_bsk: &FourierLweBootstrapKey<KeyCont>,
)
```

The parameter name `lut` does not mean plaintext. The [implementation][T3], lines 294–379, initially rotates **every polynomial** of the supplied GLWE, retains it as `ct0`, and applies encrypted CMux/external-product updates. It does not zero the mask or replace the accumulator with a public polynomial. This is direct evidence for the primitive ROSETTA needs, with the following limitations:

* This inspected FFT64 entry point requires a **power-of-two ciphertext modulus**, matching GLWE size/ring degree and modulus-switched LWE dimension. For non-native power-of-two moduli, lines 367–378 explicitly round back into the MSB-aligned representation. A rounded “53-bit” source modulus is not automatically this encoding.
* A ciphertext accumulator contributes its own error. Public-table PBS parameter/failure claims cannot be inherited unchanged; include accumulator error, affine coefficients, external products, modulus switching and comparison/index margins.
* [Sample extraction][T4], lines 89–117, enforces `output_lwe_dimension = glwe_dimension * polynomial_size` and equal moduli. A rank-one degree-2048 input therefore extracts dimension **2048**, not 1024. The available LWE key-switch primitive must be part of the independently specified client-generated key graph.
* TFHE parameters and high-level integer comparisons do not instantiate ROSETTA's referenced high-precision HomComp, exact endpoint/floor behavior, CKKS StC/CtS, ring switch or EvalMod recovery. Two serialized ciphertext families do not constitute a conversion protocol.

[T1] describes Boolean/integer TFHE and stabilizes the **high-level x86 CPU API** starting with v1.0. Do not extend that statement to stability of every low-level interface. The [M1 workflow][T5], lines 34–39 and 101–135, specifically runs core builds/tests on `m1mac`; this supports Apple-M CPU use without implying local validation.

License: [T6] is **BSD-3-Clause-Clear**, whose line 19 grants no patent license. The [README license section][T1] separately states Zama's commercial-patent policy while allowing research/development/prototyping use. Record both; do not mislabel it ordinary BSD-3-Clause or presume this paper research decision grants later commercial rights.

## 6. Alternatives and source-fidelity implications

**fhe.rs and Fheanor were checked at current source snapshots, not dismissed from historical memory.** fhe.rs's actual `lib.rs` exports `bfv` and feature-gated `mbfv`; Fheanor's README explicitly names BFV/BGV bootstrapping and research/alpha status. Their RNS machinery could support new cryptographic development, but writing a CKKS bootstrap on it is a substantially different proposal from selecting an existing mature CKKS backend. [F1–F3, H1–H2]

**OpenFHE deserves a current, stronger description than “advertises scheme switching.”** v1.6.1 has public CKKS bootstrap setup/keygen/evaluation and raw homomorphic CtS/StC declarations. Its CGGI accumulator's public `EvalAcc` accepts a mutable `RLWECiphertext`, and the implementation updates its existing elements. [O5–O6] FairMath's Rust wrapper exposes high-level bootstrap and both switch directions through `cxx::bridge`, but its inspected bindings do not expose `EvalAcc`; `build.rs` links `OPENFHEpke`, `OPENFHEbinfhe` and `OPENFHEcore`. [O2–O3] The wrapper snapshot predates v1.6.1, so compatibility is unproved. Current shared THOR/CacheMir through-Rust permission is bounded dependency/Rust FFI prototyping and separately reviewed resource-admitted primitive qualification (§1.3), superseding the historical candidate-only grant (§1.1). This remains a foreign backend; binding qualification and all numerical/security gates remain open.

Per-method blockers remain:

| Method | Backend-specific blocker after this review |
| --- | --- |
| NEXUS | Qualify raw two-key commutable encryption and uniform-ring masks under the selected representation; preserve coefficient layouts, bootstrap/scale schedule and source output disclosure. A torus representation changes the concrete masking domain and needs a security/numerical mapping. |
| THOR | Reconstruct the deferred tensor/rescale/relinearization/complexification schedule using suitable low-level primitives. High-level fused arithmetic does not certify the source kernel trace. Exact bootstrap/numerical profiles remain unresolved. |
| CacheMir | Map the level DAG to an approved, explicit cryptographic capacity profile. Relabeling arbitrary bit budgets as the source's prime levels changes the optimization problem. Freeze new primitive costs later; preserve independent VMM/K/V algorithms and retained-state error policy. |
| ROSETTA | Derive the complete ring/LWE key and encoding graph, encrypted-accumulator route, HomComp, trace division, index rounding/endpoints and recovery. Neither Poulpy's shared torus nor TFHE-rs's correct blind-rotation primitive settles that composition. |

Poulpy's generic approximation fitting and functional-bootstrap facilities must not silently regenerate the papers' missing coefficient tables or replace their numerical identity. Those remain source-resolution work. A backend adaptation does not authorize a different inference algorithm.

## 7. First bounded slice and approval boundary

### Approved bounded slice: `rust-ckks-refresh-qualification-v1`

Use **Poulpy v0.9.0**, standard-ring degree **65536**, and the existing **`n16_d35_k600_p19_c2s`** fixture. Begin with the portable exact NTT backend; qualify NEON against it before using accelerated results. This chooses an existing real refresh implementation and source-size ring while keeping a deliberately small tensor. It is a **library qualification profile**, not a claimed source cryptographic reproduction or a Qwen inference result.

Before execution, freeze dependency/toolchain identity, the parameter/key graph, the admitted plaintext interval, expected scale/width transitions, numerical thresholds and an allocation upper bound. The [contract](../../benchmarks/native/poulpy_refresh/contract.json) records these requirements and explicit blocking unknowns. Complete dependency locking, full-owner upper bounds and independent parameter-analysis receipts are missing; no encrypted execution is admitted. Review auxiliary widths and maturity evidence without lowering those requirements.

Approved intended execution, **only after complete admission and under the coordinating parent's serial execution ownership**:

1. Client creates one ownership/key epoch, including the dense secret and client-generated sparse-encapsulation/switching material. A separate evaluator state contains no secret key/decryptor; import the explicit evaluation-key package through PLLM's own boundary.
2. Encrypt one deterministic, bounded dense vector with known valid/padding slots. Independently check rotations, conjugation and a small plaintext–ciphertext affine map against a clear oracle.
3. Consume capacity to the preset's legal entry, perform one real bootstrap, evaluate another small operation, and return to the legal entry width before the second refresh. Verify restored `k`, `log_delta`, layout, nonmutation of retained inputs and client-only final decryption. Compare all slots, not only one decoded value.
4. Report maximum absolute error, RMSE, error growth, actual operations, key/ciphertext/scratch bytes and observed peak memory. Treat upstream 19-bit reference precision as a fixture claim; freeze a justified local acceptance bound before execution. Test rejected entry widths/key-layout mismatches without falling back to client refresh.

Approved cap: **one CPU thread, one live input vector, at most two sequential refreshes, 8 GiB total admitted owner envelope and ten-minute execution ceiling after separately bounded build/setup**. Include complete keys/context/setup/copies/scratch plus host reserve and zero additional swap. The frozen build-only guard budgets resolution/toolchain setup at 300 seconds / 1 GiB each and sequential binary/test compilation at 900 seconds / 4 GiB total, with jobs ≤2, 4 GiB physical host reserve and explicit disk reserve. Those are operational ceilings, not measured performance estimates or a guarantee of completion. No timing benchmark campaign is part of this slice.

A successful result would establish an owned Rust evaluator with real refresh and a tested capacity/precision contract. It would not complete NEXUS, THOR, CacheMir, ROSETTA, Qwen inference or the mature/security qualification for other parameter sets. The next crypto-specific gate for ROSETTA is an encrypted-affine accumulator test and the fully specified CKKS→small-ring/LWE→CKKS round trip; model execution follows those gates.

### Further approval actually needed

| Decision | Requested scope |
| --- | --- |
| **Dependency and maturity** | Pinned Poulpy generic primitives are approved for bounded qualification. Successful local qualification and production/security/maturity admission are separate questions. TFHE-rs remains a separate optional dependency. |
| **Representation/profile adaptation** | A distinctly named torus qualification profile is approved. Source-method representation mapping is expressly not approved and needs a separate decision. |
| **Execution** | Dependency resolution/build is allowed, jobs ≤2, pinned nightly without changing global default. Parent owns serial actual qualification. Current eager-key profile is rejected at 8 GiB; changed key residency needs a reviewed complete bound before execution. |
| **Changed method behavior, if necessary** | Obtain approval before alternative index-bit conversion, altered trace/recovery arithmetic, different bootstrap/approximation schedules or changed compiler cost semantics. Faithful resolution of missing source constants should be researched first. |
| **Foreign-backend fallback, only if chosen** | OpenFHE for shared THOR/CacheMir through Rust: bounded dependency/Rust FFI prototyping and separately reviewed resource-admitted primitive qualification permitted (§1.3); binding qualification remains open. No production/full-model or numerical/security adoption. Go/Lattigo remains unapproved; no adoption follows from native-candidate failure. |

The existing source numerical, key-ownership, circuit-privacy, output/feedback and persistent-cache gates remain. Those implementation areas belong to their respective owners; this review neither implements nor changes them.

## 8. Evidence and validation receipt

Primary sources were discovered with current web searches, GitHub release/commit/tree APIs and the crates.io `fhe` registry response, then inspected as text at immutable commits. For released candidates the release pin was used; for libraries without a suitable release pin the inspected default-branch snapshot is explicitly identified. No upstream source was executed or benchmarked; no model weights were fetched. Temporary text/archive copies were used for inspection and SHA-256 receipts. The subsequent approved build-only preparation added a standalone dependency declaration, but guards prevented resolver/compiler launch; dependencies have not been installed or built by this work.

The manifest pins nine repositories, source-input snapshots, release/version distinctions, licenses and selected-file SHA-256 values. Hashes identify inspected bytes, not full-artifact audits or authors' evaluated builds. Its two contract hashes identify the original read snapshots; concurrent work on those files is not owned by this report. Original static validation covered JSON, 21 selected-file hashes, two input hashes, 43 immutable-link targets, three local links and balanced fences. The build-only investigation adds eleven Poulpy source hashes and the admission evidence below. **No cryptographic execution or performance evidence was produced.**

### 8.1 Approved build-only investigation: explicit blocked result

The standalone [probe directory](../../benchmarks/native/poulpy_refresh/README.md) specifies the two-refresh, full-public complex-vector contract and implements **admission only**. Native code requests the public preset's Galois inventory and backend byte sizes without constructing a module, context, key, ciphertext or scratch. Python independently derives the same geometry and implements an exact binary-rational affine oracle.

**Exact memory blocker:** [preset construction][P16] gives `N=65536`, radix 52, rank 1, `dnum=7`, `dsize=4`, `k_aux=224`, hence 33 stored limbs. [DFT index/key derivation][P17] and [BSGS decomposition][P18] yield 32 distinct rotations plus conjugation. [HAL sizing][P19] stores rectangular payloads; [portable NTT types][P20] specify **32-byte** prepared coefficients (four u64 lanes), while raw coefficients are i64. One raw high-modulus key therefore needs `65536×7×1×2×33×8 = 242,221,056` bytes; prepared storage needs `968,884,224` bytes.

| Automorphism payload only | Bytes | GiB |
| --- | ---: | ---: |
| 33 raw keys | 7,993,294,848 | 7.4443359375 |
| 33 prepared keys | 31,973,179,392 | 29.77734375 |
| Raw + prepared overlap | 39,966,474,240 | 37.2216796875 |

The overlap is real: [`BootstrappingKeySet::prepare(&self, ...)`][P-key-bundle] borrows the complete raw key set while constructing the prepared set. Tensor/switching keys, contexts, secrets, setup copies, scratch and other owners are **additional**, not included in these lower bounds. Since even the prepared automorphism payload exceeds 8 GiB, an incomplete total upper bound cannot justify admission. Restricting valid slots does not shrink full-ring keys. The portable backend explicitly uses [`SerialTaskExecutor`][P21]; a small thread count does not solve this storage failure.

The first build attempt stopped before compilation at 89.27 MiB of available physical memory. The standalone `Cargo.lock` is now present.

Ordinary Python tests check integer geometry, inventory drift, fail-closed admission, exact affine composition, padding slots and finite inputs. These tests execute no upstream cryptography.

**Encrypted execution remains blocked.** It needs a key-residency design that fits the same envelope, complete setup/context/copy/scratch bounds, independent parameter qualification, and implemented client/evaluator execution with negative tests.

### Primary-source locators

All code/document locators below resolve under the commits in the manifest. Release pages and registry metadata are dated observations; they are not substitutes for immutable code pins.

* **P1:** [Poulpy README][P1] — representation, crates, backend/parity architecture, license.
* **P2–P4:** [bootstrap API][P2], [implementation][P3], [bootstrap specification/presets][P4].
* **P5–P7:** [CKKS README][P5], [CKKS multiply contract][P6], [separate core tensor/relinearization API][P7].
* **P8–P9:** [GLWE/LWE conversions][P8], [ring fold/unfold API][P9]; [ring-switch key generation][P9-keys].
* **P10–P12:** [ARM backend][P10], [public-LUT blind rotation implementation][P11], [encrypted-GLWE rotation API][P12] and [implementation][P12-impl].
* **P13–P15:** [CI][P13], [toolchain][P14], [security policy][P15]; [v0.9.0 release][P-release].
* **T1–T6:** [TFHE-rs README][T1], [blind-rotation API][T2], [implementation][T3], [sample extraction][T4], [M1 CI][T5], [license][T6]; [v1.8.1 release][T-release].
* **F1–F3:** [fhe.rs README][F1], [exported modules][F2], [crate version][F3]; [registry observation][F-registry].
* **H1–H2:** [Fheanor README][H1], [Cargo identity/features][H2].
* **O1–O7:** [FairMath README][O1], [bindings][O2], [build script][O3]; [OpenFHE README][O4], [CKKS bootstrap/stage declarations][O5], [CGGI accumulator API][O6] and [implementation][O6-impl], [macOS instructions][O7]; [v1.6.1 release][O-release].
* **S1–S4:** [`seal_fhe` API scope][S1], [crate identity/license][S2]; [SEAL v4.7.0 README][S3], [public Evaluator][S4].
* **L1–L2:** [LIT archive notice][L1], [Cargo identity/license][L2].

[P1]: https://github.com/poulpy-fhe/poulpy/blob/ca3532570ff62b96599a74f7adb85de7726b0446/README.md
[P2]: https://github.com/poulpy-fhe/poulpy/blob/ca3532570ff62b96599a74f7adb85de7726b0446/poulpy-ckks/src/api/bootstrapping.rs#L85-L150
[P3]: https://github.com/poulpy-fhe/poulpy/blob/ca3532570ff62b96599a74f7adb85de7726b0446/poulpy-ckks/src/reference/bootstrapping.rs#L429-L523
[P-key-bundle]: https://github.com/poulpy-fhe/poulpy/blob/ca3532570ff62b96599a74f7adb85de7726b0446/poulpy-ckks/src/layouts/bootstrapping_keys.rs#L53-L180
[P4]: https://github.com/poulpy-fhe/poulpy/blob/ca3532570ff62b96599a74f7adb85de7726b0446/docs/bootstrapping.md
[P5]: https://github.com/poulpy-fhe/poulpy/blob/ca3532570ff62b96599a74f7adb85de7726b0446/poulpy-ckks/README.md
[P6]: https://github.com/poulpy-fhe/poulpy/blob/ca3532570ff62b96599a74f7adb85de7726b0446/poulpy-ckks/src/api/mul.rs#L18-L158
[P7]: https://github.com/poulpy-fhe/poulpy/blob/ca3532570ff62b96599a74f7adb85de7726b0446/poulpy-core/src/api/operations.rs#L152-L208
[P8]: https://github.com/poulpy-fhe/poulpy/blob/ca3532570ff62b96599a74f7adb85de7726b0446/poulpy-core/src/api/conversion.rs#L9-L51
[P9]: https://github.com/poulpy-fhe/poulpy/blob/ca3532570ff62b96599a74f7adb85de7726b0446/poulpy-ckks/src/api/fold.rs
[P9-keys]: https://github.com/poulpy-fhe/poulpy/blob/ca3532570ff62b96599a74f7adb85de7726b0446/poulpy-ckks/src/layouts/bootstrapping_keys.rs#L323-L418
[P10]: https://github.com/poulpy-fhe/poulpy/blob/ca3532570ff62b96599a74f7adb85de7726b0446/poulpy-cpu-arm/README.md
[P11]: https://github.com/poulpy-fhe/poulpy/blob/ca3532570ff62b96599a74f7adb85de7726b0446/poulpy-bin-fhe/src/reference/blind_rotation/algorithm.rs#L799-L890
[P12]: https://github.com/poulpy-fhe/poulpy/blob/ca3532570ff62b96599a74f7adb85de7726b0446/poulpy-bin-fhe/src/api/bdd/glwe_blind_rotation.rs
[P12-impl]: https://github.com/poulpy-fhe/poulpy/blob/ca3532570ff62b96599a74f7adb85de7726b0446/poulpy-bin-fhe/src/reference/bdd/glwe_blind_rotation.rs#L40-L108
[P13]: https://github.com/poulpy-fhe/poulpy/blob/ca3532570ff62b96599a74f7adb85de7726b0446/.github/workflows/ci.yml
[P14]: https://github.com/poulpy-fhe/poulpy/blob/ca3532570ff62b96599a74f7adb85de7726b0446/rust-toolchain.toml
[P15]: https://github.com/poulpy-fhe/poulpy/blob/ca3532570ff62b96599a74f7adb85de7726b0446/SECURITY.md
[P-release]: https://github.com/poulpy-fhe/poulpy/releases/tag/v0.9.0
[P16]: https://github.com/poulpy-fhe/poulpy/blob/ca3532570ff62b96599a74f7adb85de7726b0446/poulpy-ckks/src/presets/bootstrapping.rs#L259-L290
[P17]: https://github.com/poulpy-fhe/poulpy/blob/ca3532570ff62b96599a74f7adb85de7726b0446/poulpy-ckks/src/layouts/dft.rs#L470-L592
[P18]: https://github.com/poulpy-fhe/poulpy/blob/ca3532570ff62b96599a74f7adb85de7726b0446/poulpy-core/src/layouts/linear_transformation.rs#L215-L247
[P19]: https://github.com/poulpy-fhe/poulpy/blob/ca3532570ff62b96599a74f7adb85de7726b0446/poulpy-hal/src/layouts/module.rs#L307-L339
[P20]: https://github.com/poulpy-fhe/poulpy/blob/ca3532570ff62b96599a74f7adb85de7726b0446/poulpy-cpu-portable/src/kernels/ntt4x30/types.rs#L23-L35
[P21]: https://github.com/poulpy-fhe/poulpy/blob/ca3532570ff62b96599a74f7adb85de7726b0446/poulpy-cpu-portable/src/ntt4x30/module.rs#L70-L82
[T1]: https://github.com/zama-ai/tfhe-rs/blob/187fc0b95ab35352422deec6c027d0bd8743b6db/README.md
[T2]: https://github.com/zama-ai/tfhe-rs/blob/187fc0b95ab35352422deec6c027d0bd8743b6db/tfhe/src/core_crypto/algorithms/lwe_programmable_bootstrapping/fft64_pbs.rs#L186-L248
[T3]: https://github.com/zama-ai/tfhe-rs/blob/187fc0b95ab35352422deec6c027d0bd8743b6db/tfhe/src/core_crypto/fft_impl/fft64/crypto/bootstrap.rs#L294-L379
[T4]: https://github.com/zama-ai/tfhe-rs/blob/187fc0b95ab35352422deec6c027d0bd8743b6db/tfhe/src/core_crypto/algorithms/glwe_sample_extraction.rs#L89-L117
[T5]: https://github.com/zama-ai/tfhe-rs/blob/187fc0b95ab35352422deec6c027d0bd8743b6db/.github/workflows/m1_tests.yml
[T6]: https://github.com/zama-ai/tfhe-rs/blob/187fc0b95ab35352422deec6c027d0bd8743b6db/LICENSE
[T-release]: https://github.com/zama-ai/tfhe-rs/releases/tag/tfhe-rs-1.8.1
[F1]: https://github.com/tlepoint/fhe.rs/blob/98a087f1bf5f7fa95196ebe16b0e1b0eeb632442/README.md
[F2]: https://github.com/tlepoint/fhe.rs/blob/98a087f1bf5f7fa95196ebe16b0e1b0eeb632442/crates/fhe/src/lib.rs
[F3]: https://github.com/tlepoint/fhe.rs/blob/98a087f1bf5f7fa95196ebe16b0e1b0eeb632442/crates/fhe/Cargo.toml
[F-registry]: https://crates.io/api/v1/crates/fhe
[H1]: https://github.com/FeanorTheElf/fheanor/blob/2ba00539204cc03816dd258b57fad94904f54d41/Readme.md
[H2]: https://github.com/FeanorTheElf/fheanor/blob/2ba00539204cc03816dd258b57fad94904f54d41/Cargo.toml
[O1]: https://github.com/fairmath/openfhe-rs/blob/a60b38a101e9cccbada7629245c6a79a4c65741e/README.md
[O2]: https://github.com/fairmath/openfhe-rs/blob/a60b38a101e9cccbada7629245c6a79a4c65741e/src/lib.rs#L320-L363
[O3]: https://github.com/fairmath/openfhe-rs/blob/a60b38a101e9cccbada7629245c6a79a4c65741e/build.rs
[O4]: https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/README.md
[O5]: https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/include/scheme/ckksrns/ckksrns-fhe.h
[O6]: https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/binfhe/include/rgsw-acc-cggi.h#L79-L99
[O6-impl]: https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/binfhe/lib/rgsw-acc-cggi.cpp#L208-L217
[O7]: https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/docs/sphinx_rsts/intro/installation/macos.rst
[O-release]: https://github.com/openfheorg/openfhe-development/releases/tag/v1.6.1
[O8]: https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/include/cryptocontext.h
[O9]: https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/scheme/ckksrns/ckksrns-fhe.cpp
[O10]: https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/scheme/ckksrns/ckksrns-parametergeneration.cpp
[O11]: https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/schemerns/rns-cryptoparameters.cpp
[O12]: https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/lib/schemerns/rns-pke.cpp
[O13]: https://github.com/openfheorg/openfhe-development/blob/b59e1f291965f14fbee5172cd83a20f5b856204f/src/pke/examples/CKKS_NOISE_FLOODING.md
[S1]: https://github.com/Sunscreen-tech/Sunscreen/blob/f8ee4a0dc32418f2acd9e176c6f0af73cdf68d40/seal_fhe/src/lib.rs#L4-L14
[S2]: https://github.com/Sunscreen-tech/Sunscreen/blob/f8ee4a0dc32418f2acd9e176c6f0af73cdf68d40/seal_fhe/Cargo.toml
[S3]: https://github.com/microsoft/SEAL/blob/79ad62fb50fb59880c7b717275c82fe497634639/README.md
[S4]: https://github.com/microsoft/SEAL/blob/79ad62fb50fb59880c7b717275c82fe497634639/native/src/seal/evaluator.h
[L1]: https://github.com/LIT-Protocol/openfhe-rs/blob/b0b901d0a1f6afb59387e778cbbc6c2fbb483fc9/README.md
[L2]: https://github.com/LIT-Protocol/openfhe-rs/blob/b0b901d0a1f6afb59387e778cbbc6c2fbb483fc9/Cargo.toml
