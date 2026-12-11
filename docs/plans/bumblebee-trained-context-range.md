# BumbleBee trained context: first uncertified contract

**Status: generated proof only.** Pinned source admission still ends at
resident K/V → QK scores. The first missing contract is a reviewed range
certificate derived from the exact authenticated trained Q/K/V projection
descriptors for the existing Q20 context profile. In particular, no
authenticated trained value of `B` is known to satisfy `B <= 4*S_q*S_k`.
The weighted-V bound is also uncertified. Score parity and publisher hashes
alone certify neither bound; observed score or V maxima are not certificates.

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
