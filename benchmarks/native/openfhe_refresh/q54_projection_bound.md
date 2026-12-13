# Seed 643: conditional Q21 → Q20 error discriminator

**No-go for certification.** The last O/skip stage can afford **0.009**
absolute complex error per incoming attention coordinate under the hypotheses
below. This is a sufficient target, not an observed or proved attention error.
The unconditional triangle bound already loses at the two final rescales.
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
  per root of the prescribed active/zero slots. A sufficient check is
  sparse support at stride 16 and each of 8192 integer coefficients within
  **one** of the exact scaled inverse transform (8192/D < e). This includes
  `FFTSpecialInv`, binary64 scaling and `llround`; half-unit rounding alone
  does not establish it. Check actual encoded polynomials against outward
  transforms, or prove the encoder bound separately. No such check is assumed
  to exist today.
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
  complex sup error E ≤0.009, each product is bounded by
  `(1+E+7K)(w+e)`; even 64 terms plus `7K/D` stay below one for both
  S choices. Require Q21 and Q20 products > `16*(2^43)^2`; inverse
  transform bounds then leave ample centered headroom locally, including
  skip (clear magnitude ≤1/64). Incoming no-wrap is a separate obligation.

## Reproduce from the repository root

`L=11.314 > sqrt(128)`. The bound is `clear_upper + A E + B` per row.
`B` includes scale drift on the clear projection; the factor `1+d`
also multiplies all pre-rescale errors. Use exact `Fraction` arithmetic.

```sh
PYTHONPATH=python python -B - <<'PY'
from fractions import Fraction as F
import numpy as np
from examples.benchmarks import openfhe_fixed_upstream as u
s,b,k = u._generated_composition_operands()
c = u._checked_generated_candidate(s,b,k)
u._split_generated_candidate(c)
assert u._CLEAR_PLAN == 'b61ff17a2185da3335d0d5cb2d53d4db49a14e5f498b15ab744148b1025cbaf0'
assert np.max(abs(np.frombuffer(c.output,dtype='<f8'))) <= 2**-14
original = u._program
seen = []
def inspect(*args, **kw):
    result = original(*args, **kw)
    if 'prefix' in kw:
        x = np.array(result[0]).reshape(2,128,32)
        assert np.max(abs(x)) <= 1 and np.array_equal(x[:,:64],x[:,64:])
        seen.append(kw['prefix'])
    return result
u._program = inspect
report,_ = u._replay_candidate(s,b,c.wire,c)
assert seen == [4,4,5,5,6,6] and report['status'] == 'deterministic-slack'
assert report['tower_path'] == (54,45,44,(43,24),21,20)
N,D,e,w,d,L = 131072,2**42*F(9999,10000),F(1,2**29),F(1,16384),F(2,10**12),F(11314,1000)
for S in (N,4096):
    K = (20*N*(1+S)+F(21*39*N*N,2**290))/D
    R = N*(1+S)/(2*D)
    A = (1+d)*128*L*(w+e)
    B = (1+d)*(448*(w+e)*K+14*K/D+128*L*e)+128*L*w*d+2*R+L*e+39*N/D
    margins = [F(row['remaining_slack'])-B-A*F(9,1000) for row in report['rows']]
    assert len(margins) == 6 and (min(margins)>0 if S==4096 else 2*R>u.UPSTREAM_L2)
    print(S, [m*10**12//1 for m in margins])
PY
```

For S=4096, `A < 0.088394`, `B < 0.000192776`. Remaining L2 slack
rounded **down** in units of 10^-12 at E=0.009:
`[11682472, 11681750, 11683423, 11684111, 11683569, 11683239]`.
For S=N, `2R > 0.003906` even at E=0: this bound cannot certify.

## Missing input and next regression slice

Extend the existing replay with separate **conditional** complex radii at
the six Q21 head outputs. First test the O-stage inequality above with
exact rational inputs. Reject any changed wire, fixture, phase, context
(including actual ordered primes/scales), execution binding, noncanonical
or understated radius, and any row exceeding 1/1000. Test the worst row
at and just above its rational threshold, S=N refusal, and a changed
giant/rescale order. Compare claimed radius to the maximum recomputed
total, not just the limit. Keep `replay_fixed_tail`'s external verification
mandatory: a caller-selected execution digest cannot authenticate a trace.

Still needed: a bound for Q54 source encoding/encryption through RMS,
QKV/RoPE, repack and resident KV through both attention heads including
inactive lanes and replicas. Propagate products as `|x|r_y+|y|r_x+r_x r_y`,
charge each active digit's lift in relinearization before rescale, expand
physical rotation chains, and account for FLEXIBLEAUTO alignment constants
and extra reductions in `AdjustLevelsAndDepthInPlace`. Neither clear domain
checks nor terminal samples supply E, encoder accuracy, or execution binding.
