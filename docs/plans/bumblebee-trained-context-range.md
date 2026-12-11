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
