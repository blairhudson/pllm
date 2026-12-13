# Seed 643: conditional Q21 → Q20 error discriminator

**No-go for certification.** The last O/skip stage can afford **0.009**
absolute complex error per incoming attention coordinate under the hypotheses
below. This is a sufficient target, not an observed or proved attention error.
Using the generic secret bound `S=N` loses at the two final rescales.
Neither result says an encrypted run failed. No protected proof is issued.

Scope: `b32bf1cd7a683d51fbfc4a22a153a950d8c1f2d1`, generated 4/1/1
`CONTINUATION_PRE64`, clear wire SHA-256
`b61ff17a2185da3335d0d5cb2d53d4db49a14e5f498b15ab744148b1025cbaf0`,
OpenFHE `b59e1f291965f14fbee5172cd83a20f5b856204f`. Compare mathematical
decryption in the canonical embedding to the exact real clear program inside
`_replay_candidate`'s intervals, before tail or randomized client Decode.
Use all N roots (including conjugates and all sparse-packing replicas), not
just 4096 sampled slots. Each row selects 128 distinct roots; a consistent
average over replicas also satisfies the bound by convexity.

## Conditions and derivation

* Honest exact modular arithmetic, matching keys and no centered-message wrap.
  N=131072, 4096 slots, REAL, FLEXIBLEAUTO, HYBRID 54Q/20P, two digits
  of 27, noise scale one, native 64, no reduced noise. Require exact scale
  words `a` at Q21 and `b` at Q20 both in `2^42(1 ± 0.0001)`,
  `|a²/(q_drop b)-1| ≤ d=2e-12` using exact rationals. Require
  `Q21/P ≤ 2^-290` on **products** of the actual primes. These are
  acceptance predicates, not inferred from bit labels. D is the scale floor.
* Require all O plaintexts and secret-key skip plaintexts within `e=2^-29`
  per root of the prescribed active/zero slots. Check the actual polynomial
  against an outward all-root transform, or prove an encoder bound separately.
  For the coefficient shortcut, require both the actual polynomial and the
  exact scaled inverse transform to have support at stride 16, and compare
  their at most 8192 coefficients using the exact scale of each encoding.
  For one coefficient unit, the triangle shortcut requires `min(a,b) >= 2^42`. At scale floor
  `D=2^42*9999/10000`, `8192/D = (10000/9999)*e > e`; instead require
  an error of at most `9999/10000` coefficient units per coefficient.
  The check covers `FFTSpecialInv`, binary64 scaling and `llround` together.
  Half-unit rounding alone does not establish it. The experiment supplies
  no actual encoder evidence.
* `S` bounds the largest secret evaluation magnitude. Always `S ≤ N`.
  For one iid uniform ternary secret, real and imaginary weight squares
  each sum to N/2 at every odd root. Hoeffding and union over N/2 conjugate
  pairs give `Pr(max > 4096) ≤ 2N exp(-4096²/(2N)) = 2^18 exp(-64)
  < 2^-74`. This is **one** ideal-sampler event for all phases, keys derived
  by automorphisms and rotations; no independence of rounding errors.
  Require this sampling model or a certified local secret norm cap. No
  failure allocation for earlier stages follows from this event.
* `discretegaussiangenerator-impl.h` inversion sampler at default 3.19
  returns coefficients bounded by `ceil(12.006106*3.19)=39` on success.
  `rns-pke.cpp::EncryptZeroCore(privateKey)` therefore costs `39N/D`
  for skip. For a coefficient cap C, the **whole** unnormalized root vector
  has L2 at most NC by Parseval. Use this once per polynomial, not once
  per feature. `DropLastElementAndScale` uses centered conversion
  (`mubintvecnat.cpp`), so two component remainders after division cost
  `R=N(1+S)/(2D)` per rescale.
* Q21 has one active digit. In `keyswitch-hybrid.cpp` and
  `dcrtpoly-impl.h::ApproxSwitchCRTBasis`, the unsigned CRT lift is a sum
  of 21 terms each below Q21 per coefficient. The evaluation-key error
  times this lift divided by P costs at most `21*39*N²*2^-290` in root L2
  before scaling. `base-leveledshe.cpp::EvalAutomorphism` permutes before
  `ApproxModDown`; each component subtracts a P lift below 20P per
  coefficient before division. Thus use
  `K=(20N(1+S)+21*39*N²*2^-290)/D` per baby rotation and `K/D` per
  degree-two giant rotation. This does not treat approximate division as
  nearest rounding. Automorphisms preserve L2. Modular identities apply
  to the decrypted combination, not small individual ciphertext components.
* `provider_probe.cpp::accumulate_dense_projection` and `evaluate_packed_block`:
  two heads, each 8 giants × 8 babies, 7 chained baby rotations, 7 giant
  rotations **before one rescale per head**, then equal-level addition and
  canonical scale reset before skip. No ciphertext product or automatic
  level matching here. The baby errors enter `2*8*sum(range(8))=448`
  times through weights bounded by `w+e`, `w=2^-14`. Plaintext products
  include the cross term. With clear context magnitude ≤1 and incoming
  complex sup error E ≤1 (including the tested threshold), each product is
  bounded by
  `(1+E+7K)(w+e)`; even 64 terms plus `7K/D` stay below one for both
  S choices. Require Q21 and Q20 products > `16*(2^43)^2`; inverse
  transform bounds then leave ample centered headroom locally, including
  skip (clear magnitude ≤1/64). Incoming no-wrap is a separate obligation.

## Reproduce from the repository root

`L=11.314 > sqrt(128)`. The bound is `clear_upper + A E + B` per row.
`B` includes scale drift on the clear projection; the factor `1+d`
also multiplies all pre-rescale errors:

```text
A = (1+d) * 128 L (w+e)
B = (1+d) * (448 (w+e) K + 14 K/D + 128 L e)
    + 128 L w d + 2 R + L e + 39 N/D
```

Use exact `Fraction` arithmetic:

```sh
PYTHONPATH=python uv run --no-project --with numpy --with msgpack \
  python -B -m examples.benchmarks.openfhe_q54_error_bound
```

The experiment reuses the generated replay, pins the audited packing and
operation regions of the source, and checks the value suffix and clear row
layout independently of the installed native implementation. This is
checkpoint-free CPU evidence about the clear replay and modeled inequalities.

For S=4096, `A < 0.088394`, `B < 0.000192776`. Remaining L2 slack
rounded **down** in units of 10^-12 at E=0.009:
`[11682472, 11681750, 11683423, 11684111, 11683569, 11683239]`.
The limiting row is position 1 (zero-based). Its exact modeled threshold
`(remaining_slack - B) / A` is approximately `0.00913215647878`: equality
fits all six replay margins, and adding `10^-12` exceeds that row's margin.
For S=N, `2R > 0.003906` even at E=0: this bound cannot certify.

## Missing execution evidence

Actual ordered primes/scales, encoder accuracy, incoming no-wrap, valid
secret/noise hypotheses, separately bounded all-root complex radii at the
six Q21 head outputs, and independent execution binding remain obligations.
A caller-selected execution digest cannot authenticate a trace.

Still needed: a bound for Q54 source encoding/encryption through RMS,
QKV/RoPE, repack and resident KV through both attention heads including
inactive lanes and replicas. Propagate products as `|x|r_y+|y|r_x+r_x r_y`,
charge each active digit's lift in relinearization before rescale, expand
physical rotation chains, and account for FLEXIBLEAUTO alignment constants
and extra reductions in `AdjustLevelsAndDepthInPlace`. Neither clear domain
checks nor terminal samples supply E, encoder accuracy, or execution binding.
