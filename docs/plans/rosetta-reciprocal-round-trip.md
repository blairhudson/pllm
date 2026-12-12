# ROSETTA: proposed four-segment reciprocal round trip

**D37 / R-S design only, 24 October 2026; source baseline `7fa07d74`.**
**4 November 2026 — D65:** separately labelled, independently parameterized
odd-modulus specification study approved; preserve paper algorithm, ownership and
security targets. Existing proposed constants/scales/knobs remain unselected;
derive exact manifest and obtain independent review, then separate adoption before
implementation. No unavailable evaluated-constant/parity claim or modulus/backend/
profile adoption; original funding/custody/source/admission/Native HOLDs and caps stay.
No backend adoption, numeric deployment, key generation, build, encrypted test or
method-completion claim or implementation/execution grant. Memory-campaign metrics/claims remain unchanged.
**Executable specification incomplete:** HomComp internals, phase-faithful index
quantization, exact cryptographic manifest, joint security/error analysis and
complete owner bounds are missing.

## 1. Evidence, choices and reusable owners

| Class | Binding |
| --- | --- |
| Known paper/source | [Contracts §§7.2–7.4](../../paper/methods/encrypted-computation-contracts.md#72-segmented-lut-algorithm-preserve-the-encrypted-accumulator), [independent F6](../../paper/reproduction-contracts/encrypted-inference.md#f6--rosetta-requires-blind-rotation-of-encrypted-accumulators-not-generic-public-lut-pbs): four segments, 2048 local entries each; encrypted affine accumulators; ring degrees 65536/2048, final LWE dimension 1024; source rounded 53/41-bit moduli, 13 usable CKKS levels, StC/CtS/EvalMod depths 3/4/8. These are not exact primes or qualified parameter sets. |
| Proposed here, not evaluated-source numerics | The finite input grid, half-open range, coefficients, phase/scale conventions, independent small/LWE keys, level-4 endpoints, rounding/error targets and ceilings below. No inherited paper precision, calibration or performance. |
| Missing evidence | Author-evaluated manifest/authority and exact HomComp algorithm attachment; RNS/special primes, decomposition, error/secret distributions and encapsulation graph; DFT/EvalMod coefficients/schedules; circular/related-key and circuit-privacy analysis; primitive error/failure and allocator-inclusive bounds. Approval supplies none of these. |

Reuse [coefficient layout](../../crates/pllm-core/src/coefficient_layout.rs) for
negacyclic monomials, extraction and odd-modulus inverse/trace algebra (already
bounded to degrees ≤4096). [Repacking](../../crates/pllm-core/src/coefficient_repacking.rs)
frames are BFV/degree4096, not an interchangeable CKKS or LWE transport. The
[coefficient converter](../../crates/pllm-core/src/coefficient_conversion.rs) is
clear bounded arithmetic, not encrypted conversion or an error proof.
Reuse [level/scheme planning and shared SSA](../../crates/pllm-compiler/src/encrypted_level_schedule.rs),
its [trace bridge](../../crates/pllm-compiler/src/encrypted_level_trace_bridge.rs)
and graph/owner validation. No parallel ROSETTA planner, sampler or authority.

Recovery means **ModRaise + CtS + EvalMod + actual scale restoration**, never a
metadata level increase. [Existing refresh contract](../../benchmarks/native/poulpy_refresh/contract.json)
and [Rust backend review §4](../../paper/methods/rust-he-backend-qualification.md#4-poulpy-substantial-current-capability-material-representation-difference)
describe a distinct, blocked torus qualification: its widths, errors and keys do
not qualify this RNS round trip. No torus inverse-trace or Lattigo adoption.

The [Torus64 rotation reference](../../crates/pllm-core/src/torus_cmux.rs)
can now rotate an encrypted accumulator given an LWE whose components already
lie on the `2N` rotation grid. Its degree-eight synthetic test checks all 16
rotations against an independent polynomial oracle, including negacyclic sign
changes, and rejects off-grid inputs before mutation. It does not implement
`Quant4096`, derive an index from CKKS, or qualify keys, noise, or CKKS recovery.

The separate [CKKS/CGGI selector row control](lwe-row-storage.md#native-evidence-and-rounding-contract)
verified dense/packed post-extraction switching on a native fixture and
recorded a binary64 rounding discrepancy against the exact oracle.
Its compatibility mode preserves coefficientwise binary64 rounding;
neither that mode nor exact coefficientwise rounding supplies ROSETTA's
whole-phase `Quant4096`.

## 2. One exact proposed scalar function

Define `RNE` as mathematical nearest integer, ties to even, including negatives;
generate everything with exact rational/integer arithmetic, never binary64 fits.
The qualification domain is **only** `x=X/2^20`, integer `2^20≤X<16·2^20`.
This constrains public test fixtures; it does **not** quantize an arbitrary model
intermediate or establish a private-input range. Such input lacks admission.

For `s=0,1,2,3`, set `tau_s=2^s`, `tau_4=tau_end=16`, `Nbr=2048`,
`h_s=2^(s-11)`, `l_si=tau_s+i·h_s`, `u_si=l_si+h_s`, `0≤i<2048`.
Use reciprocal secants, not four total affine pieces:

```text
a_si = -1/(l_si*u_si)                 b_si = 1/l_si + 1/u_si
aHat_si = RNE(2^24*a_si)/2^24         bHat_si = RNE(2^44*b_si)/2^44
S = sum(j=1..3) [X >= 2^20*tau_j]
I = floor((X - 2^20*tau_S) / 2^(9+S))
phi(x) = aHat_SI*x + bHat_SI
```

This generator uniquely fixes all **8192 coefficient pairs**; q-dependent
encoded operands below become concrete only when the exact primes are supplied.
At a segment boundary, equality chooses the **right** segment, `I=0`. At every
local boundary equality chooses the right interval; immediately preceding grid
point chooses the left interval. `x=1` is `(S,I)=(0,0)`; largest valid grid point
is `(3,2047)`. **`x=16`, below 1, off-grid and above 16 are outside this proposed
contract, not clamped, wrapped, extrapolated or silently mapped to entry2047.**
Reject known invalid fixtures before encryption. This is an explicit half-open
adaptation of the paper's displayed closed range; no encrypted runtime range
test/decryption is inferred. General-model endpoint handling remains blocked.

For exact secants, relative error is `(x-l)*(u-x)/(l*u)`, at most
`1/(4*2048*2049)`; absolute error is no larger on this domain. Quantizing the
slope contributes `<2^-21` absolute error (`x<16`); intercept contributes
`≤2^-45`. These algebraic bounds do not cover encryption or conversions.

## 3. Representations, HomComp and floor without a rounding/clamp shortcut

Use `R_H=Z_Q[T]/(T^65536+1)` and `R_S=Z_Q[Y]/(Y^2048+1)`, `Y=T^32`,
rank one after switching. Coefficient ciphertext convention is `b+a*s=m+e`;
sign changes for another primitive API require a proved adapter, not relabeling.
The proposed exact prime manifest must have distinct odd primes `q0` (53-bit),
`qj` (41-bit, `j≥1`), each `1 mod 131072`; `Q_l=product(q0..ql)`.
Exact prime values, auxiliary moduli and roots are **unknown**. Full largest
simultaneous cryptographic modulus including auxiliary material must respect the
source 1763-bit envelope; that bound is not a composite security proof.

**Source-level selector obstruction, not encrypted execution.** The paper's
[§3.1.2](https://arxiv.org/html/2609.16915v1#S3.SS1.SSS2) specifies floor;
the [§3.2](https://arxiv.org/html/2609.16915v1#S3.SS2) example at 1.2 does not
distinguish floor from nearest. The half-shift/RNE construction below is this
frozen proposal, not a recovered paper algorithm. At HE3DB pin
`1d8d7827baf32b4094b7547aeeaa9faf59253b26`, TFHEpp's
[`gatebootstrapping.hpp`](https://github.com/zhouzhangwalker/HE3DB/blob/1d8d7827baf32b4094b7547aeeaa9faf59253b26/thirdparty/TFHEpp/include/gatebootstrapping.hpp)
supports encrypted-accumulator `BlindRotate` with `num_out=1`: body switching
uses floor, mask switching uses round-half-up (`RHU`).
[`tlwe.cpp`](https://github.com/zhouzhangwalker/HE3DB/blob/1d8d7827baf32b4094b7547aeeaa9faf59253b26/thirdparty/TFHEpp/src/tlwe.cpp)
fixes phase `B-sum(A_j*s_j)`;
[`cloudkey.cpp`](https://github.com/zhouzhangwalker/HE3DB/blob/1d8d7827baf32b4094b7547aeeaa9faf59253b26/thirdparty/TFHEpp/src/cloudkey.cpp)
constructs domain-bit bootstrapping keys, and
[`detwfa.cpp`](https://github.com/zhouzhangwalker/HE3DB/blob/1d8d7827baf32b4094b7547aeeaa9faf59253b26/thirdparty/TFHEpp/src/detwfa.cpp)
implements CMUX, yielding negacyclic `Y^(-J)`. The local
[converter](../../crates/pllm-core/src/coefficient_torus_conversion.rs) is body-first:
`B=R_T(b)`, `A_j=-R_T(a_j)`; its output must be reordered to masks-first,
body-last, not passed unchanged to TFHEpp.

For `T=2^64`, `N=2048`, `M=4096`, `n=1024`, the resulting selector is
`J=floor(M*B/T)-sum_j s_j*RHU(M*A_j/T) mod M`. A source-level algebraic
witness exists for every odd 53-bit `q`: set `t=floor(q/(3*M))`,
`a_1=a_2=t`, other masks zero, `s_1=s_2=1` and other secret bits zero, and
`b=q-2*t+p`. For the segment route choose `p=0`; for the interval route use
segment 3's `B_3=4096`, `X=K_3+B_3/2`, and
`p=RNE(q/(8192*M))`. Write `r=M*t/q`, approximately `1/3`, and
`u=M*p/q`, either zero or approximately `1/8192`. The body's ideal scaled value
`M-2*r+u` both floors and rounds to `M-1`; each nonzero adapted mask has value
`M-r` and rounds to `M`, equivalent to zero modulo `M`. Torus-conversion
perturbation is at most `2^-53` rotation cells per component, with no tie or
boundary crossing here. Thus `J=4095`, while whole-phase RNE is zero. This is a
wrong rotation: the constant of `Y^(-4095)*C` is `-c_2047`, not `c_0`; it is not
an ordinary entry 4095 or an automatic numerical-value failure. No actual
reachability, frequency or failure-probability claim follows. Alignment alone
still leaves a body-floor bias requiring proof. Both `S` and `I` need a
compatible phase-faithful attachment; HomComp, return-key transitions, circuit
privacy, funding and admission remain open. This bounded source analysis adopts
no numeric profile, authority, cap, ranking or publication 0/10 change.

Input/output CKKS scale is `Delta=2^36`. Proposed StC layout is
`coefficient[2j]=Delta*Re(slot[j])`, `coefficient[2j+1]=Delta*Im(slot[j])`.
Only logical slot0 contains `x`; other 32767 complex slots are zero. Inverse
recovery returns `phi(x)` to slot0 and zero to all padding slots. These are
transform semantics, not an implemented/certified DFT matrix or cost-free map.
The small-ring `C_x` retains scale `Delta`, so its constant phase is `2^16*X`.
Produce companion LWE `C_X` by **modulus restriction** `Q1→q0` preserving scale,
coefficient extraction and explicit key switch. Do not confuse restriction with
rescaling by q1 or torus rounding.

**HomComp:** require the paper's high-precision comparison, three calls, with
input phase `2*C_X - 2*2^16*K_j + 2^16`, `K_j=2^20*tau_j`; its semantic bit
is `[X≥K_j]`, including equality. Output is LWE under `s_L`, phase
`beta*bit`, `beta=RNE(q0/4096)`. Sum the three ciphertexts for encrypted `S`.
Proposed input-error requirement is `|e_X|≤2^16/64`; threshold separation is at
least one integer X unit before errors. HomComp must preserve this margin and
the output rotation cell; a low-resolution sign/PBS promise is insufficient.
**Internal source algorithm, PBS/decomposition schedule and its precision proof
are not recovered.** Interface semantics are frozen, implementation is blocked;
no generic public-LUT comparison substitute is approved.

For floor, let `B_s=2^(9+s)`, `L_s=4096/B_s` and `K_s=2^20*tau_s`.
The identity `I=RNE((2*(X-K_s)-B_s+1)/(2*B_s))` is exact on the declared grid:
both sides of every integer boundary have strict margin `1/(2*B_s)` from a tie.
At `Q1`, build one encrypted index polynomial with four occupied coefficients:

```text
A_s = RNE(q1*q0*L_s/2^40)
Bidx_s = RNE(q1*q0*L_s*(-2*K_s-B_s+1)/2^25)
C_idx = Rescale_q1(C_x * sum_s A_s*Y^s + sum_s Bidx_s*Y^s)
```

Plain operands are residues modulo Q1. `Rescale_q1` is componentwise centered
nearest division by q1 into q0; odd q1 excludes integer half ties. Its error is
not zero. Blind-rotate `C_idx` by encrypted S; **extract constant without trace**,
key-switch 2048→1024, then require an encrypted phase-faithful `Quant4096`:
rotation must equal `RNE(4096*whole_LWE_phase/q0)`. The selected ideal rotation is
the floor above. Require total normalized rounding/extraction/key-switch error
`<1/(2*B_s)`, uniformly `<1/8192`. No decryption computes that phase.

**Concrete missing implementation, not a zero-error assumption:** simply RNE
each LWE component can change the resulting phase by up to
`(1+||s_L||_1)/2` rotation cells (≤512.5 for binary dimension1024), vastly larger
than the interval margin. The same issue applies to selecting S. Neither raw
component switching nor Lattigo's odd-adjusting helper qualifies `Quant4096`.
A phase-correction/compatible encoding attachment, including any extra keys,
operations and noise, is required for **both** index routes. It is not supplied
here. Extra correction work must be charged as conversion, with any algorithmic
deviation returned for approval; it cannot be concealed inside the six lookup
rotations. No real floor of a noisy guess, clamp or public reciprocal LUT.
4096 is the rotation group size, not an adopted torus coefficient modulus;
encrypted accumulators and normalized traces remain over odd q0.

**Generated precision discriminator.** Run
`python -B benchmarks/research/rosetta_denominator_contract.py` from the repository
root. At a Q20 boundary, a synthetic odd 53-bit modulus gives true phase
−65,536 for `X=K−1`. Componentwise RNE plus modular summation gives zero
at 46 bits (selects equality incorrectly) and −1,024 at 47 bits. On the
declared grid with `|e_X|≤1024`, 47-bit switching spends less than 32,800
source-phase units of the 63,488-unit sign margin, assuming exact encrypted
summation before sign. For the local floor, 35-bit switching spends at most
`1025/16777216` rotation cells and leaves a strict residual budget of
`959/16777216` cells after grid error in the widest segment.

This identifies a precision target, not a fitting encrypted algorithm.
A naive 47-bit carry-save sum of 1,025 words uses 48,081 full-adder cells
before final carry. One PBS per cell would exceed the 32-PBS HomComp cap;
that cost assumption is not a lower bound on every implementation. Exact
encrypted summation, sign, output-cell encoding and odd-ring CMUX still
need compatible client-generated evaluation keys and a noise, privacy and
cost qualification. The 190-code ingress guard gives no selector margin,
and these grid bounds do not resolve approximate CKKS inputs straddling a
threshold.

**Installed rotation obstruction.** Even if the caller uses RNE for both
body and masks, take two fixed complementary masks with binary secret bits
one: their dot is zero modulo q. The `K−1` and `K` comparison bodies encode
−65,536 and +65,536; both body shifts become zero modulo 4096 and the mask
shifts are identical. Once only shifts reach the rotation, there is no
remaining phase information to distinguish those signs. The two one-third-cell
masks above also give `4095` against whole-phase `0` on both index routes
under separate RNE. The generated test compares exact recombined-phase RNE
with integer-remainder component RNE and the negacyclic `C + (Y^shift−1)D`
update in [`rotation.rs`](../../benchmarks/native/rosetta_cggi_step/src/rotation.rs).
Distinct sentinels verify `−c2047` versus `c0`. These are deterministic
arithmetic counterexamples; they give no reachability or frequency bound.

**Bound-selector feasibility gate.**

Each interface below is required. Missing compatibility, provenance, schedule,
key/error bound, or complete cost rejects before encrypted evaluation. A
working public oracle cannot satisfy an encrypted interface.

| Interface | Required binding and semantics |
| --- | --- |
| `BoundSelectorInput` | Authenticate immutable source, graph, context and exact parameters, active lane, scale/level, source/destination keys, request, epoch and predecessor/ordered rows. StC from H level4/scale36, rank32 downswitch and entry trace to rank-one S at Q1/scale36; keep that parent for the affine accumulators. Companion restrict/extract/KS goes to L at q0. Require a producer proof of the exact Q20 grid and half-open range plus a uniform `abs(e_X)≤1024` bound in **original phase units**. Public fixtures check bindings by equality only. Approximate off-grid intervals can contain two possible inputs on opposite sides of K or a local boundary; reject without the required producer proof. No rounding onto the grid or hidden exclusion zone. |
| `WholePhaseSign` | For each of three thresholds, preserve a whole signed 47-bit modular phase (or prove equivalent exact behavior) through encrypted carry/sum before sign. Produce LWE under L with phase `beta*bit` plus bounded noise. Sum the encrypted bits to form S; prove its output-cell budget separately. The 47-bit clear bound leaves more than 30,688 original phase units beyond the component-switch charge; it does not price or qualify encrypted sign. |
| `Quant4096` | Produce encrypted canonical rotation controls for S and I. For I, rotate the encrypted biased affine index by S, extract without trace and switch 2048→1024. Require the exact grid floor via whole-phase RNE (35-bit conditional route above), with all affine, rotation, extraction, switching and control errors inside the strict cell margin. S requires the separate `<1/4` cell budget from §5. Both require correction/encoding proofs and keys. |
| `EncryptedRotation` | Apply `Y^(-J)` to both components of the actual encrypted accumulator at degree2048 and odd q0 under S. Bind controls to the same request/epoch and accumulator edge. Price either a phase-faithful direct LWE blind rotation with compatible coordinate rows, or an encrypted index-bit→odd-ring CMUX attachment with compatible bit material. Native CGGI consumes public shifts and coordinate rows at its fixed 54-bit odd modulus (the dense Q25 route uses dimension1305); it does not compute carries or produce encrypted index bits. `torus_cmux` consumes already aligned words and wraps modulo `2^64`; its ciphertexts and rows do not supply odd-q0 rotation. |

The client decrypts only the final CKKS ciphertext; the evaluator gets no
clear selector bits, intermediate phases, accumulator plaintexts or secret
keys. Exact cell identity is checked independently of the final `2^-18`
reciprocal absolute error limit. Neither gives credit toward the independent
190-code Q25 ingress guard. The Python reference executes arithmetic, public
fixture binding/refusal checks, and counts known work. Its blocked verdict
reports missing attachments; it does not implement encrypted admission,
provenance verification, row/replay enforcement, or state retirement.

For each segment construct, online and still encrypted,

```text
P_s = Rescale_q1(C_x * sum_i RNE(q1*2^8*aHat_si)*Y^i
                           + sum_i RNE(q1*2^44*bHat_si)*Y^i)
```

This gives nominal output phase `2^44*(aHat_si*x+bHat_si)` at q0; coefficient
encoding/rescale errors remain in the ledger. For `BR(C,J)=Y^(-J)*C`, rotate
each encrypted `P_s` by encrypted I and normalize-trace its constant to `c_s`.
Gather `sum_s Y^s*c_s`, rotate by encrypted S and normalize-trace once more.
All coefficients include encrypted x; none becomes a public affine LUT.
Trace is `2048^-1*sum_{g in Gal(R_S)} sigma_g` modulo each **odd** limb. Reuse
the existing coefficient-layout automorphism/inverse algebra for this exact
proposed doubling schedule, where `sigma_g(Y)=Y^g` modulo `Y^2048+1`:

```text
z = 2048^-1 * C                         # BOTH ciphertext components, FIRST
z = z + KeySwitch_to_s_S(sigma_-1(z))
for k = 0..9:
    g = 5^(2^k) mod 4096
    z = z + KeySwitch_to_s_S(sigma_g(z))
```

Each right-hand side uses the preceding z. These 11 stages enumerate all 2048
odd automorphisms; consecutive exponents `5^1,5^2,...` are not this schedule.
Client owns s_S and creates the named Galois switching-key family
`TraceKeys_S={sigma_g(s_S)->s_S: g=-1,5^(2^k), k=0..9}`; server retains its
evaluation-key backing through every dependent trace. Entry trace needs the
Q1-compatible family; lookup traces need q0-compatible material. Derivation or
restriction between those key owners, auxiliary moduli, decomposition and their
raw/prepared coexistence remain UNKNOWN, not an implicit shared-key credit.
Do not divide fresh key-switch errors by2048 after the sum: modular division need
not be small real division. Derive bounds in the displayed order, including
propagation of each switch error through later additions/automorphisms. Charge
inverse word multiplies, every automorphism/key switch and live scratch inside
trace. This is an algebraic specification, not an adopted cryptographic circuit
or qualified implementation. Existing torus shifts or bare integer division are
not inverse trace.

## 4. Complete key/conversion and proposed level graph

All secrets belong exclusively to client. Server has only evaluation material,
contexts and ciphertexts; no intermediate decryption/re-encryption or numeric
debug export. Client decrypts **only final returned CKKS output**. Fixed public
fixture oracles do not supply clear online activations to evaluator.

| Edge / material | Required relationship; never implicit |
| --- | --- |
| CKKS encryption, DFT/conjugation/relinearization and refresh | Propose independent binary full-ring H and uniform ternary weight192 full-ring E, with both encapsulation switch directions. This assignment is **not** recovered paper key custody/distributions; source reports weight192 with encapsulation, not this complete graph. Error distributions and exact manifests remain unresolved. Do not borrow Poulpy's dense1024/sparse32 choices. |
| `H→S` degree65536→2048 | Decompose plaintext as `sum_{r=0..31} T^r*m_r(Y)`. Secret splitting creates rank32 small-ring relations; client-generated switching material must convert those **complete** relations to proposed independent binary rank-one `s_S∈{0,1}^2048`. Raw coefficient splitting is not a ring switch. Retain or stream all necessary cosets/backings explicitly. |
| Scalar extraction | Constant sample has vector `(a0,-a2047,...,-a1)` under `vec(s_S)`, dimension2048, modulus q0. Nonconstant message terms require the entry shift/trace; extraction alone selects only one phase. |
| `vec(s_S)→s_L` | Client supplies decomposed LWE switching key to proposed independent binary `s_L∈{0,1}^1024`; same q0. Not truncation, zero padding, first1024 coefficients or an unexplained related secret. Used for companion X and selected index, plus internal HomComp outputs when required. |
| Blind rotation and HomComp | RGSW evaluation material under s_S for all 1024 s_L bits; complete gadget/auxiliary/noise and index-output keys. Encrypted accumulator must survive, including its original mask/error. HomComp's additional domains/keys are unknown and must be attached, not assumed covered by BRK. |
| Phase-faithful rotation indices | Both S and I require `Quant4096` under the named index key domain. Any correcting/decomposition keys and intermediate domains remain unspecified; raw 2048→1024 switching does not supply them. Missing attachment rejects the round trip. |
| Trace / return `S→H` | Small-ring Galois keys; embed `Y=T^32`, then switch embedded `s_S(T^32)` to H with client material. Include all automorphism and ring-switch errors and encoded scale44. |
| Recovery | H→E at q0, ModRaise under E, E→H at Q17, then full CtS/EvalMod/relinearization/rotation keys. Raw ModRaise does not remove q0 multiples. Joint analysis must include **cycles** `H→S→L→S→H`, H↔E and every auxiliary modulus; separate per-key security estimates are insufficient. |

**Complete-domain mask lifecycle, unresolved.** Each edge must name its input
and output mask domain (all coefficients and active RNS limbs of the full ring,
or the complete LWE vector), its joint distribution and retained key/randomness
owners. Uniformity is not a per-valid-slot property. A uniform element projects
uniformly only through a proved surjective map onto the stated target domain;
the proof must also cover any joint distribution subsequently required. Coset
splitting of a uniform full-ring mask is a coefficient bijection to the complete
32-coset tuple, not a proof that the resulting rank32 relation has a uniform
rank-one mask after secret switching. Likewise, canonical modulus restriction
has a surjective projection argument, whereas rounded rescaling/modulus
switching needs its own distribution analysis. Embedding `Y=T^32` occupies a
proper subspace and does NOT itself yield a uniform complete full-ring mask.
Neither embedding nor key switching may silently claim to restore uniformity.

Required mask-distribution proofs for H→S, extraction/2048→1024 switching,
HomComp/index correction/BR, S→H and H↔E/recovery remain UNKNOWN. For each
edge requiring restoration, an attachment must name the proposed
rerandomization/sanitization operation, client/evaluator randomness custody and
freshness/retirement rule, source and destination key owners, full-ring/modulus
sampling law, extra operations and error/failure bounds. It must price retained
inputs, new outputs, randomness, evaluation keys and temporary/prepared backing
BEFORE releasing prior owners. No particular restoration algorithm, secret-key
implementation or new executable node is adopted here. Uniform masks are NOT
circuit privacy: returned ciphertext distributions, model-dependent error and
client-visible evaluation material need a separate circuit-privacy argument.
Missing either attachment blocks encrypted execution, including any claim that
the clear coefficient converter or public graph/trace validator supplies it.

Only proposed external edge is **CKKS level4/scale36 → level4/scale36**:

| Stage | Proposed typed transition; not presently a legal capability |
| --- | --- |
| Entry | StC `4→1`, scale36; ring-down, constant alignment and normalized entry trace at Q1. Companion modulus restriction/extraction/KS to q0/level0. |
| Evaluation | Five affine ciphertext–plaintext products/rescales `1→0`; encrypted selection/traces at q0. Result scale44. |
| Return | Reverse ring switch at level0/scale44; H→E; ModRaise `0→17`; E→H; CtS `17→13` depth4; EvalMod `13→5` depth8; one **additional charged** plaintext restoration/rescale `5→4` producing scale36: `Rescale_q5(C_EvalMod * RNE(q5/256))`. Its nominal encoded phase is multiplied by `2^-8` before declaring derived scale36; encoding error is charged, never a metadata-only fix. |

These scales/depth budgets are required interface targets; exact DFT, EvalMod,
rescale and normalization schedules remain missing, so **currently legal edge
set is empty**. Public planner maximum stays13; intermediate recovery level17 is
internal to an atomic hybrid contract (or separately validated internal SSA with
maximum17), not a level17 ordinary-compute option. Different required depth or
entry scale demands a revised proposal, never an implicit extra prime/refresh.
Recovery period is exactly `lambda=q0/2^44`. CtS must expose values
`phi+lambda*K`; require joint wrap bound `|K|≤256`. Ideal EvalMod returns
`lambda*(t-RNE(t))`, `t=K+phi/lambda`, including padding phi=0. The actual
depth-eight approximation, normalization/rescales and joint error/wrap proof
are missing. This functional target does not invent an EvalMod coefficient set.

## 5. Error, work and complete owner accounting

Required error graph is: input encoding → StC → ring-down/alignment/entry trace
→ X restriction/extract/KS → HomComp×3 → S; and retained C_x → index affine/
rescale → BR(S) → extract/KS/MS → I; retained C_x → four encrypted affine
polynomials/rescales → BR(I)×4/trace×4 → gather → BR(S)/trace → ring-up →
ModRaise/CtS/EvalMod/scale restoration → final decoding. Each arrow needs a
specific absolute/phase bound, failure probability, parameter/key identity and
owner overlap; correlated errors cannot be assigned independent probabilities.
Entry must bound the **whole error polynomial**, not only extracted X: affine
polynomial multiplication convolves its coefficients and amplifies their norm.
Include H→E and E→H errors and every `Quant4096` correction edge.

Proposed final maximum absolute error against **1/x** is `2^-18`, not paper RMSE.
Entry requires X-unit error ≤1/64, segment rotation error <1/4 cell and interval
rotation error strictly below the margin above. Reserve ≤`2^-21` each for lookup
accumulator error, return ring-switch error and complete recovery/decoding;
encoding beyond the frozen numeric coefficients gets ≤`2^-24`. Together with
secant/coefficient/input perturbation bounds these fit `2^-18` **conditionally**.
They are proof obligations, not estimates or successful decryptions. At most256
failure events/round trip, each ≤`2^-93`, imply ≤`2^-80` for ≤32 round trips by
union bound, without independence. Neither these tails nor 128-bit security is
proved. Each event must bound the entire vector, including all coefficients,
padding slots and key rows, not silently reuse a per-slot tail. Unknown bounds
stay unknown; no approximate selector repair/fallback.

Lookup count is exactly **3 HomComp / 5 plaintext–ciphertext products / 6 blind
rotations / 5 traces**, excluding HomComp internals and conversion. Index
selection uses extraction, not a sixth lookup trace. Add **five lookup rescales**,
one entry trace, all ring/secret switches, two external extract/KS routes,
modulus rounding, StC and complete recovery including the additional restoration
product. Count internal HomComp PBS/BR/KS/traces separately; do not bill recovery
as ModRaise alone, or equate a round trip with one generic public-LUT PBS.

For this outlined route: six BR (one index selection, four local lookups,
one gather selection), five affine products **and** five rescales, six
normalized traces × eleven key switches = **66 trace KS** including entry,
and **two LWE KS** (X and I), before internal or additional conversion work.
One example four-row binary BR key is
`1024 coordinates × 4 rows × 2 components × 2048 coefficients × 8 bytes =
128 MiB` raw. This is example geometry; it gives no gadget qualification,
owner-peak bound or required number of independent BR keys. Prepared backing,
coexistence and additional key families are unpriced. Encrypted carries,
correction/encoding for both selectors, and recovery (including the extra
restoration product/rescale) remain unknown. The complete ≤32 PBS **per
HomComp**, ≤256 vector failure events **per round trip** at ≤`2^-93` each,
and §5 complete owner/resource ceilings (including ≤8 GiB aggregate) have
no demonstrated fit.

Reuse `PublicHybridRoundTrip(entry,evaluate,recover)` only after all three costs
are known. Bind it to `PublicCiphertextCapability`/shared SSA, physical states,
immutable parents and owner lifetimes. The validator checks consistency, **not**
cryptographic authority. Unknown cost/error/owner bytes reject; do not put zero
or an invented `error_assumption` identifier into the registry.

Named proposed ceilings for the **next qualification, not execution permission**:

| Limit | Finite scope |
| --- | --- |
| Geometry | One active scalar, standard complex slots32768, degrees65536/2048, LWE2048→1024; four segments ×2048 entries. No toy-security dimension reduction. |
| Key/parameter records | ≤32 named key families, ≤64 RNS limbs, ≤64 gadget digits/row and ≤131072 key rows, with full serialized/prepared backing sizes. These are rejection ceilings, not proposed secure decomposition parameters; missing actual geometry rejects. |
| Public oracle work | ≤32768 cases covering every segment/local boundary and grid neighbors, including rejection of tau_end; exact arithmetic ≤256-bit scalar intermediates; all8192 coefficient pairs, ≤1 MiB table metadata. Exceeding a limit rejects, never truncates. |
| Encrypted work, if later separately admitted | ≤32 fresh single-scalar round trips, one key epoch/thread, no warmups; ≤32 internal PBS per HomComp and ≤256 failure events per round trip. Missing HomComp schedule cannot be set to zero or shortened to fit. |
| Shared records | Per scalar circuit: ≤4096 operations/values, ≤65536 nested SSA records, ≤100000000 validation-work units and 64 MiB metadata. ≤64 live logical ciphertext values; key ciphertext records are separately charged, not hidden by this cap. No unbounded per-case history. |
| Complete owners | ≤8 GiB aggregate ceiling, host reserve≥4 GiB, zero added swap/swapout; ≤4 GiB temporary disk plus ≥8 GiB disk reserve. Future separate build ceiling900 s/4 GiB, setup600 s within8 GiB, encrypted execution600 s, one CPU thread. No build or cap increase authority inferred from D4. |

Owner bound must include client secrets, randomness/encoders, every raw/prepared
key and their coexistence, imported copies, all full-ring/coset/small/LWE
backings, all four affine accumulators, HomComp scratch, DFT/NTT/EvalMod contexts,
recovery's expanded-RNS buffers, scale restoration, transport/serialization,
allocator/runtime arenas and final decoding. Charge new output/scratch/recovery
**before** releasing inputs; shared views retain entire backing. Do not shrink
keys because only one slot is valid. Total/key residency bounds remain unknown;
current 8 GiB admission is **not established**.

## 6. Separate next decision and acceptance

Proposed selectable wording: **“Approve R-Q1 independent bounded public
arithmetic/oracle tests for this named half-open/grid/secant proposal and
attachment review under §5 ceilings. Do not adopt these numerics in a model,
select a backend, generate keys or run cryptography. Return exact HomComp,
prime/key/security/error/recovery and full-owner attachments before requesting
R-Q2 encrypted primitive qualification, including phase-faithful index conversion.”**
Deferring R-Q1 leaves D37 design only.

R-Q1 is only a proposed later decision, not current approval; D38 does not
authorize it. Before it is eligible, freeze a public-only task manifest within
§5's existing case/table/256-bit ceilings: exact case enumeration, finite total
arithmetic-operation and trace-validation work, aggregate live owner bytes,
wall/CPU time limits, and output record/byte limits. These additional limits are
currently UNKNOWN, so no oracle implementation, sweep or calibration run is
authorized. Its scope may cover exact rational grid/boundary/index identities
and the displayed trace algebra only; results confer no encrypted authority.

R-Q2, if separately approved after those missing attachments, must exercise real
encrypted affine accumulators; every equality/neighbor and rejected tau_end in
independent public oracles; both extraction dimensions/key domains; wrong-key,
scale/level/layout/rounding failures; all padding slots after client-only final
decryption; complete operation/owner ledger and immutable retained input. No
status substitution, public LUT, client refresh or threshold weakening.
Even a successful R-Q2 would not qualify source-evaluated constants, universal
range/security, automatic joint scheme/level placement, multi-head sharing,
private KV/output/feedback, full-model quality or complete ROSETTA performance.

### Next feasibility discriminator

First price a concrete odd-q0, L1024 whole-phase encrypted carry/sign-to-β
schedule with bound client-generated keys. It must separate the fixed
opposite-sign `K−1`/`K` pair at each `e_X∈{−1024,0,+1024}` (the affine
comparison doubles that perturbation), fit ≤32 internal PBS per HomComp and
prove summed S error `<1/4` rotation cell across all three comparisons.
The arithmetic switch bound alone does not establish any of these encrypted
properties. This is an attachment review, with execution held; both corrected
quantizers, encrypted odd-ring rotation and complete round-trip fit remain
open.

**Conditional radix-8 arithmetic discriminator.** The generated denominator
reference tests a candidate whole-phase sign schedule using `Q=p·q0`. Its
parameter hypotheses are a reviewed odd 53-bit prime `q0≡1 mod 131072` with
`0<2^53−q0≤2^24`, and a distinct compatible 53-bit auxiliary prime `p` in
the same congruence class. The fixtures check range, congruence and
coprimality only. A prime/root/RNS manifest for the actual key domains
remains required. Lift every L1024 word exactly by `p`; the signed lifted
phase is `W=p·(D+2e_X)` modulo Q. In these formulas `D` is the nominal
comparison, `u=2^k/Q`, and all encoded constants use integer ties-even.

* For `k=48,45,…,15` add `RNE(bias/u)` to W, with bias 1024 once and 256
  subsequently. For each of `f1`, `f2` in turn independently project each
  current component to `2^k` and take the resulting phase's low 12 bits
  for the LUT. Subtract `RNE(f_j(code)/u)` plus that PBS's error from W.
  The rounded projection is never fed back as a component of W. The
  phase-level integer surrogate probes extremal codes within total
  projection error ±190; it does not simulate independently rounded words.
* At `k=12`, bias by 256 and project once. The signed negacyclic LUT is
  `+RNE(Q/8192)` on `[0,2048)` and its negative on `[2048,4096)`.
  Recenter by another `RNE(Q/8192)` and componentwise RNE down to q0 for
  `beta·bit` plus error, with `beta=RNE(q0/4096)`. The reference checks
  phase-level final RNE separately from the bound on component down-round.
* The independent rational oracle starts at `D/32` with residue 2048,
  takes `c=floor((ideal+bias)/4096)` at each stage, and feeds `512c` to
  the **oracle** for the next stage. Prime gap contributes `<130` codes
  at entry and `2e_X` contributes `<65`. At each round the entire first
  projection interval remains in one f1 half, and the entire corrected
  second interval stays in that carry's translated `[1024,3072)` f2
  identity branch. The post-f2 residual is `<191` codes; at the next
  stage it contributes `<191/8`. The oracle is monotone and reaches
  `−512` or `0` before the final 256 bias; neither final interval touches a
  sign seam. Tests cover 36 threshold-neighbor/endpoint and error cases,
  all eight radix residues, and both projection extrema. The smallest
  congruent gap outside the assumed window refuses. In the rounded-state
  negative control at `K,e_X=0`, k45 projection 67 gives f2 index 1091
  with retained wide phase versus 901 with rounded feedback, crossing
  the translated seam and changing f2 from 1091 to −2949.

**Error, event and resource ledgers are conditional.** Under full balanced
base-256 decomposition (14 digits), rank-one degree2048, and absolute row
error support ≤39, the proposed per-PBS coefficient charge is
`E=39·128·(1024·28·2048+2048·14)+1 = 293274648577` wide units. The
arithmetic separately charges ≤1/2 wide unit per rounded correction and
bias. In projection units `(E+1/2)·2^48/Q` is small enough for the `<191`
residual bound. The summed S cell bound is
`3·4096·((E+1)/Q+513/q0)<1/4`, including final two half-cell encodings,
L1024 component down-round (≤1025/2 q0 units) and β encoding (≤1/2).
Native decomposition, convolution/KS, hard error support and absence of any
additional error at those edges are hypotheses. No sampled tails are used.

There are 25 PBS (one BR/extract/KS each), 25 separate component projections
and 25,600 external products per comparison, with no traces in this
schedule. The ≤32 PBS ceiling is per HomComp. Three comparisons contribute
75 projection events per request, leaving 181 of the 256 events for all
other edges. Conditional on fresh independent width-one rounding terms
across each projection's 1025 components given prior history (binary or
ternary secret coefficients), and 64-bit threshold mean drift
≤`1025/2^64`, Hoeffding gives
`2·exp(−2·189²/1025)<2^-94` per projection. A combined `2^-80` ledger over
the 51 candidate requests below would follow if **all** events met
`2^-94` (`51·256·2^-94<2^-80`); projection alone does not establish that
ledger and the existing `2^-93` other-edge ceiling is insufficient at
full occupancy. Conditional centering, independence, sampler arithmetic
and how support is guaranteed or charged need separate verification.

Example raw key payloads for 16-byte Q words: 28,672 BR rows
(`28,672·2·2048·16` bytes = 1792 MiB) and 28,672 KS rows
(`28,672·1025·16` = 470,220,800 bytes). These counts do not bound resident
keys, prepared representations, scratch, transport buffers, peak owner RSS
or timing. The Q≈106-bit RNS blind rotation and full key switch
`L1024→S2048→L1024` are missing; the installed odd54/Q25 and torus64 paths
do not supply them.

**Native no-go for these parameters.** A static primal lattice security
screen at the fixture's 106-bit modulus put the L1024 key-switch exposure
near 48 bits and the S2048 blind-rotation exposure near 75 bits under a
random-lattice heuristic (ADPS16/Bai–Galbraith GSA with BDGL16 reduction
cost). These estimates are enough to rule out carrying this candidate
forward as a 128-bit profile. They do not establish exact security or
account for public key cycles, joint exposure, or circuit privacy. Dense
scans also account for about 54.7 GiB of logical key operand reads per
sign, separate from measured memory or latency. Larger illustrative
domains bring raw keys above 15 GiB and exceed the projection-error
seam with the current dense rounding bound. A replacement needs a joint
128-bit security and `2^-94` projection-tail screen plus priced key
residency before native work. Both quantizers, the actual-cell/authenticated-entry
witness, odd-ring selector rotation and recovery remain unqualified.

### Future native canaries (before wider R-Q2)

Before requesting execution, attach an exact reviewed prime/gadget/level/key
manifest and named native primitives for whole-phase sign, quantization and
odd-ring encrypted rotation. Attach the complete priced schedule through
recovery and its per-edge key, mask distribution, circuit privacy, error/tail
and owner bounds under §5. Freeze fixture/source identity, exact command and
fault list; obtain separate authorization. Missing an attachment blocks the
request for an encrypted test.

**Honest selector qualification stays held pending a priced independent
binding witness.** At `X=2·2^20`, the adjacent ideal secants for `(S,I)=(0,2047)`
and `(1,0)` both return `1/2`; even after coefficient rounding, either passes
the final `2^-18` tolerance. An independently computed expected cell tells
us what should happen, but does not identify the cell actually used in an
encrypted return. Require a witness that binds the actual S and I used in
the affine route and any crafted intermediate words to their derivation
from the same honest authenticated entry. Price its keys, work, error,
failure events, state and owner peak, and preserve client-only final
decryption. No such witness or entry provenance construction is available.

Each campaign below is a separate candidate for future authorization, with
its own ledger, one fresh client-owned key epoch, one thread and the full
§5 ceilings. Use fresh request identities except for the deliberate replay.
For a full route, provision evaluation material for H→S, extraction/KS
`vec(S)2048→L1024`, HomComp and both quantizers, odd-q0 rotation under S,
trace at Q1/q0, and `S→H→E→H` recovery. Only logical lane0 is active.
Bind source/graph/context, exact level and scale (entry `4/36→1/36`,
q0 affine output `0/44`, return `0/44→17→13→5→4/36`), keys, request,
predecessor and row order.

| Campaign | Candidate roster and acceptance | Maximum charged requests |
| --- | --- | ---: |
| Synthetic marker | Fixed zero-dot comparison pair at zero perturbation (two), plus the one-third-mask segment and local-index cases (two). A separately qualified test circuit may return only final CKKS markers distinguishing signed cells in real encrypted odd-ring accumulators, without public selector injection or intermediate decryption. This could establish a synthetic circuit property only; it provides no honest entry, affine-route or reachability evidence. | 4 |
| Honest affine | All three `K−1/K/K+1` triples at each `e_X∈{−1024,0,+1024}` (27); last interior local boundary in segment 3 at `X=16·2^20−4096` and both grid neighbors (3); `X=2^20` and `X=16·2^20−1` (2). The binding witness must pass for the actual cell in every request. Final lane0 error against `1/x` must be `≤2^-18`, with all padding within the same bound. | 32 |
| Honest-route faults | One successful request at `X=2^20` seeds the replay test; submit that request once again (one replay probe). Use one attempt each for `tau_end`, missing grid proof, missing range proof, ambiguous off-grid fixture, wrong key, epoch, level, scale, lane, layout, row, predecessor, or substituted request identity (13 probes). Faults must yield no returned ciphertext, retire admitted one-use state and leave retained input unchanged. | 15 |

Charge every request entering encrypted execution, even if it fails before
return; reserve capacity for every fault attempt, including replay, until a
pre-execution refusal is verified. The seed is counted once and also provides
the replay target; the replay attempt is a separate charge. There is no
cross-campaign reuse, no warmup, and no retry credit. Stop on missing ledger
entries, wrong cell, fault bypass or an error-budget miss. These refusal
criteria are future native requirements, independent of CPU fixtures.

With the required ≤256 vector events per charged request at `≤2^-93` per
event, the conditional union bound for any one campaign is `≤2^-80`.
Conservatively charging the entire proposed roster across all three gives
`(4+32+15)·256·2^-93 = 51·2^-85 < 2^-79`, without independence. The original
`2^-80` bound does not apply to the combined roster. No tail bound, native
fault result or encrypted acceptance is established here.
