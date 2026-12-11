# BumbleBee trained context: first uncertified contract

**Status: generated proof only.** Pinned source admission still ends at
resident K/V → QK scores. The first missing contract is a reviewed range
certificate derived from the exact authenticated trained Q/K/V projection
descriptors for the existing Q20 context profile. In particular, no
authenticated trained value of `B` is known to satisfy `B <= 4*S_q*S_k`.
The weighted-V numerical bound follows from the authenticated V owner's
existing floor25 limit and five-row geometry; binding that owner to a
trained context admission is still pending. Observed score or V maxima
are not certificates. See the trained score result in the method
evidence at `c34de353`.

## Trace from the existing owners

1. `resident.prepare_pinned` calls the joined reader with publisher config
   and shard pins and independent Q+K and K+V selection pins. The reader
   authenticates both selection transcripts on the same shard and checks
   both before constructing the owner. The plan commits those pins, the
   actual public projection tensors and biases, gamma, and the cohort.
2. Each `RadixProjection` commits its `RawDotPlan` (weight/bias digests,
   scales, radix bounds, RoPE coefficients and lane permutation, wide
   endpoint bounds), limb bounds and the exact floor25 contract. A signed
   wide endpoint `[-b, b]` gives an absolute floor code bound
   `ceil(b/2^25)`, including the negative endpoint. `RadixKVPlan` commits
   five ordered K/V pairs, validates uniform scale within each role, and
   keeps V separate from K's rotated scale. `WideQueryPlan` binds the
   terminal Q and the same K schedule.
3. For each of 14 query heads `h` and each of five causal rows `t`, use
   `B[h,t] = sum_i Q[h,i]*K[t,h//7,i]` over 64 nonnegative lane bounds.
   `WideQueryPlan.score_bounds` computes these from the owners. The score
   code scale is `S_q*S_k`, where each scale is codes per real unit. A head
   width of 64 divides the real score by 8, so `B = max(B[h,t])` gives
   `|logit| <= B/(8*S_q*S_k)`. The existing profile requires
   `B <= 4*S_q*S_k` (inclusive) and `B < 2^62` for the signed exact floor.
4. The existing profile uses `R=2^20`, exact floor into Q20, quadratic exp
   `R + x + floor(x*x/(2*R))`, and four floored Newton steps starting at
   `round(R/5)`. For `|x| <= R/2`, the polynomial code is in
   `[5R/8,13R/8]` and the five-term denominator is in `[25R/8,65R/8]`.
   The initial denominator product after scaling is below `2R`.
   For a nonnegative reciprocal code `u < R` with product below `2R`,
   the update stays nonnegative and is bounded by `R²/D + 1 < R`
   (complete the square in the Newton quadratic, then allow one code
   for flooring the denominator product). This also keeps the next
   scaled denominator product below `2R`. Each probability code is bounded
   by `2R`, including the fixed-point floors. Hence each weighted
   accumulator is bounded by
   `W = 2R * max_c(sum_t V[t,c])`, using the same channel over all five
   rows from the unrotated V owner. Require strictly `W < 2^62`;
   the terminal exact floor by `R` returns the resident V code scale.
5. `ExactDecodeContext` commits score ID and scale, ordered V owner IDs
   and scale, both full bound tables, and the Q20 schedule. Existing
   context setup compares this descriptor to the resident composition and
   binds its fingerprint and exact slots before execution. That setup
   still rejects pinned context. A future certificate must bind the same
   publisher/selection pins, owner and execution digests and reject before
   context correlation issuance on missing, mismatched or excessive bounds.
   It cannot grant trained context merely by setting the generated flag.

## Minimal producer certificate

The checkpoint-free `certify_selected_owner` control takes the same
`RadixKVQueryPlan` used for score execution and the trusted four-pin
selection tuple. It reuses the owner's grouped QK bounds and the Q20
descriptor's admission checks. The certificate carries only `B`, `W`
and a commitment to the four ordered pins, plan/session/request, and
the context fingerprint. The fingerprint covers the ordered Q/K/V
producer operations, their units and bounds, and the exact Q20 schedule.
Verification recomputes the certificate from the verifier's trusted
owner and selection; an unkeyed commitment alone does not authenticate
an externally supplied owner or pins. No private projection, score,
cache value, activation, or material enters the certificate.

The authenticated reader already checks both transcripts on one
publisher-pinned shard before preparing the resident owner. A future
integration must derive the certificate inside that trust boundary
from the same prepared owner and verified pins, and check it before
context material issuance. This change does not wire trained context
into the shared owner or runtime. Generated tests use synthetic pins
committed by the existing preparation path; selection, producer role,
row order, or row-substitution errors cannot reuse the certificate.

The public geometry is hidden width 896, 14 query heads, two K/V heads,
64 lanes per head and five causal positions. The admitted V endpoint
contract is `wide_bound < 2^62`; floor25 therefore gives each V lane
`ceil(wide_bound / 2^25) <= 2^37`. For the existing Q20 probability
envelope `2^21`, the five-row accumulator obeys
`W <= 5 * 2^58 = 1,441,151,880,758,558,720 < 2^62`. This proof applies
to the exact authenticated unrotated V owner; no separate trained
V magnitude calibration is needed for the accumulator's signed gap.
Trained FP64 context error is still unknown.

Q/K floor25 geometry alone gives `64 * (2^37)^2 = 2^80`; the
score owner tightens this to `B < 2^63`, which still does not imply
`B <= 4*S_q*S_k`. The sparse generated proof passes with `B =
124,588,202,857,930` against `140,737,488,355,328`. A generated
same-geometry, ring64-safe owner with a wider Q envelope refuses
before material issuance. Thus the precise missing trained result
is the authenticated Q/K bound and exact scale for the trained
selection, or a tighter verified producer derivation if its existing
bound table is too wide.

## Which gate to try next

Try the existing envelope first, then the exact per-lane producer box.
Both are deterministic admission from authenticated public descriptors,
before any online material. The box uses the existing quantized weights,
encoded bias, radix code limit and integer RoPE coefficients. For output
lane `i` with partner `j`, combine coefficient vectors **before** taking
absolute values: `m = a_i*w_i + b_i*w_j`. Center is
`a_i*bias_i + b_i*bias_j`; radius is `32512 * sum(abs(m))`. These endpoints
are exact on the full signed activation code box, a superset of the
admitted normalized input domain. Apply mathematical floor25 to both
endpoints, bound each Q/K product by its four corners and sum signed
intervals over the 64 lanes. The resulting score envelope is
conservative: it ignores cross-lane and shared-row dependencies.
This does not change any execution rounding or the Q20 approximation.

Generated public corners exercise negative floors, bias, and partner
coefficient cancellation. A generated rescued owner has coarse
`B = 155,735,634,382,008`, exact-box envelope `129,888,031,034,886`,
and limit `140,737,488,355,328`. The doubled-Q control remains ring-safe
but refuses even with the box: `103,910,086,993,684` exceeds
`70,368,744,177,664`. Weights and bias must match the owner commitments,
and the proof commits its algorithm and bound tables. The proof code
only makes and verifies the descriptor certificate; current runtime
admission still uses the old envelope and generated-only ownership.

Before hashing or evaluating weights, the proof checks canonical
row-major signed int32 Q/K words (`896×896`, `128×896`), float32
per-lane positive finite scales, and the radix255 code domain. It then
reuses the projection's weight and limb validation and checks canonical
encoded bias against its separate commitment. Q and K signed int8
views preserve the bytes and digest but fail both certificate issuance
and verification. Same-byte unsigned, reshaped, or column-major
representations fail the same boundary.

| Option | Reuse and sequencing | Numeric and resource impact |
| --- | --- | --- |
| Exact producer box | Reuse authenticated Q/K inputs, exact floor25, score and V owners, and Q20 checks; verify before issuing material. Bind proof version, bound tables, owner and selection, then use that same certificate in schedule admission. | No added numeric error or MPC slots/bytes. Price radix limb validation and public integer scans over `(896 + 5*128)*896 = 1,376,256` coefficient pairs, scratch and certificate custody; prototype uses bulk Python lists, so measure or bound a streamed version before a trained quote. |
| Request-private two-role gate | After QK retires its score material, keep scores shared; compare each signed `c` to inclusive `±4*S_q*S_k`, securely AND all results and reveal one bit. Release prequoted context material only after authenticated accept; refusal must retire gate material and produce no context. Requires separately admitted one-use comparison, reduction, and two-phase custody; existing floor protocol does not provide a reviewed signed interval comparison. | Same accepted numeric profile; a straightforward shape has 140 signed predicates plus 69 binary ANDs combining 70 lane flags (and 70 ANDs to make flags from the two predicates). Price comparisons, rounds, buffers, deadline and retirement separately. Avoid signed wrap in predicate construction. The bit, including its timing/publication behavior, explicitly leaks whether all 70 logits are in range; repeated or adaptive requests can amplify leakage. No private scores or per-lane flags may open. |
| Wider fixed profile | Keep ring-safe QK and resident V, but require a new public envelope and reviewed schedule. Admit before material issuance. For example at `|x| ≤ 1`, the same quadratic has ideal denominator range `[2.5,12.5]` over five rows, so current reciprocal start `1/5` can exceed Newton's safe initial product 2. | At `x=-1` ideal quadratic is `0.5` versus `exp(-1)≈0.368`; existing parity cannot transfer. Reprove finite-word positivity, reciprocal convergence, error/mass, and strict V accumulation; quote any changed coefficients, shifts, masks, products and peak resources. No wider profile proposed for activation. |

The cheapest discriminating trained evidence is the actual Q/K producer
box maximum and exact `S_q*S_k` (with signed-gap check) derived inside
the authenticated selected owner's preparation, compared alongside
the existing coarse maximum. Retain provenance, algorithm ID and the
public checked inequalities, not observed request scores. If the box
passes, the existing numeric profile can proceed to independent
trained-context parity after reviewed admission integration. If both
envelopes refuse, this certifier cannot admit the existing trained owner;
that result alone does not prove an actual request exceeds the domain.

### Live seam to review before shared changes

1. Start in `resident.prepare_pinned`, after
   `key._read_bounded_checkpoint(..., include_query=True, include_value=True)`
   succeeds. It checks the publisher config against the bytes read,
   stages both selections using one publisher-pinned shard descriptor
   and compares both selection digests. `prepare_pinned` checks both
   returned selection digests again. Carry those verified digests and
   the exact publisher pair checked by that call in one internal
   preparation result; don't accept replacement pins from a caller,
   verifier, certificate or peer. Bind to the resulting prepared
   composition, plan, session, request and ordered Q/K/V descriptors.
2. At `_prepare` / `_prepare_radix_kv_planes`, make the canonical Q/K/V
   signed weights and per-lane units immutable before packing and
   certification. `_source_array`, `_freeze_array`-backed activation
   planes and Q bias, and `RawDotPlan`'s immutable tuples already have
   suitable backing; the radix quantizer's int32 values and float32
   scales only clear `WRITEABLE` on owned arrays, which can be set
   again. Use the existing `_freeze_array` bytes snapshot once per
   producer array, not after proof or at each row. `_plan_rotation`'s
   encoded K/V biases likewise only clear the flag on their allocations;
   freeze them once at preparation as well. Peak quote
   must cover original and frozen arrays overlapping: the three
   weight/unit snapshots alone account for 4,133,376 B before copy
   temporaries, bias and proof work.
3. Pass that same frozen prepared bundle through certificate production
   and dispatch. Q packing (`_deliver_radix_query`) and K/V scheduling
   and packing (`_radix_kv_schedule`, `_run_projection`) consume the same
   coefficient and scale arrays; role-local final lanes consume its
   exact encoded biases. Any necessary wire serialization derives from
   those arrays in canonical order and is checked by the existing
   receiver digest/limb admission. Retain immutable backing through
   final consumption and retirement; do not re-quantize, re-read, or
   accept a replacement bundle between certification and use. Exact
   typed/role-ordered proof checks precede context quote/slots, provider
   setup, dealer inventory, and report staging. Reject mismatched
   request, selection, bytes, order, or bounds before these effects.
4. A caller-only integration cannot execute the refined schedule:
   `_prepare` refuses `context=True` with pins, `RadixKVQueryPlan`
   constructs context from the coarse table and generated-only flag,
   and `NativeKeyCache.__init__` checks equality with
   `composition.context_plan()`, then exact slots and peer fingerprint.
   Audit regression confirms it rejects a refined descriptor before
   looking at peer or material, even when the coarse table also
   passes. The smallest reviewed change must let the composition
   own the certificate-approved descriptor and use it consistently
   for quote, slot creation, fingerprint and both role checks, while
   retaining coarse generated and score-only callers. Keep the
   current runtime paths unchanged until that shared change is reviewed.

Checkpoint-free tests check the proposed bytes backing against writable
aliases and round-trip the exact Q/K/V words consumed by projection
packing. Certifier tests cover substitution/replay and strict V bounds
without issuance. Terminal integer/FP64 parity of the existing generated
path is separate evidence; it does not execute the refined certificate.

## Checkpoint-free evidence and resource estimates

`examples.benchmarks.qwen_bumblebee_context_proof` recomputes the owner
envelopes independently and compares them to the generated descriptor. It
does not process shares. The sparse fixture gives `S_q=2^23`, `S_k=2^22`,
`S_v=2^19`, `B=124,588,202,857,930` against limit `140,737,488,355,328`;
`|logit| <= 62,294,101,428,965/140,737,488,355,328` (about `0.443`).
`W=10,909,216,931,840` against exclusive limit `4,611,686,018,427,387,904`.
Tests exercise the inclusive score boundary and first failing code, the
strict weighted boundary and last representable step below it, dense
refusal, and rejection of the score-only owner. Injected endpoints are
descriptor test inputs, never certificates.

The generated schedule has logit shift 28, 4,732 multiply triple elements,
1,218 exact mask elements and 23,772 carry triple elements. Its quote
adds 27,770,240 bytes to the score subtotal (913,248 bytes bare material
per role plus copies, frames, tensors, metadata and oracle/report
allowances). With the 25% margin and 2 GiB reserve the generated launch
estimate is **3,398,187,968 bytes**. Applying that same increment to the
pinned score subtotal would put the launch estimate at **4,633,310,248
bytes**, conditional on identical geometry and shift and excluding any
new certificate-specific cost. A trained quote must be recomputed from
admitted trained scales, exact slots and complete resource custody
before execution. Neither figure is a measurement or live authorization.

After range certification, trained-context integer and independent FP64
parity remain separate requirements: the polynomial is an approximation,
and range safety alone cannot establish terminal-context accuracy.
