# Seed 643: conditional value reduction → Q21

**Stop at the Q23 rotations.** Even granting exact weights, values and
reciprocal at their respective inputs, the deterministic HYBRID error
allowance below is too large for this transfer. This is failure of a
sufficient bound, not evidence of actual error. The target 9/1000 is
provisional (`fd972854`, pending independent review). No runtime error,
authentication, trained-domain or admission conclusion follows.

## Cut and indexing

Use `b32bf1cd7a683d51fbfc4a22a153a950d8c1f2d1`, generated 4/1/1,
OpenFHE `b59e1f291965f14fbee5172cd83a20f5b856204f`, and the clear
wire checked below. Compare mathematical decryption to the exact clear
program enclosed by `_replay_candidate`. With N=131072, index odd roots
by exponent ±5^j mod 2N, j=0..65535. Sparse clear slots repeat at
j mod 4096 (stride 16 in coefficients); include both signs, all 16
replicas and both 2048-slot halves. Positive rotation h reads j+h mod
65536 on the same sign. Errors need not repeat. In each 32-slot feature
plane lane 4d+r has token (d+r) mod 8. The eight-term window starting
there can cross a feature or replica boundary. Never fold it back into
the starting plane or discard inactive rows.

`provider_probe.cpp::evaluate_packed_block`, `evaluate_packed_plan` and
`ckks_diagonal_chain.py::mean_centered_attention_context` give the same
SSA suffix for each head. Qn means level 54-n, canonical scale a_n,
degree one after each record. Q/K enter at Q43; V (2) at Q24 includes
all resident appends. W (103, Q27) and I (125, Q23, scaled reciprocal)
are separate input obligations, even though I depends on W.

* 126: align W to V; multiply, relinearize at Q24 and rescale to Q23.
* 127–133: add rotated copies of the running vector at offsets 4,8,16
  via **1,2,4** physical +4 switches respectively. No rescale. Call
  133 Z. 134–136 double Z three times; 137 multiplies by packed
  c=1.9388229855976111 (binary64) and rescales to Q22, giving T.
* 138: align I to T; multiply, relinearize at Q22 and rescale to Q21.
  For both alignments n→m (27→24, 23→22), FLEXIBLEAUTO
  `AdjustLevelsAndDepthInPlace` multiplies by a scalar integer h from
  `GetElementForEvalMult` (operand `RealBig(level_m-1)/a_n/a_n`,
  scaled at a_n, positive round), drops n-m-1 towers without division,
  then rescales once by the last Q(m+1) prime and resets scale. No
  switch here. This costs two additional rescales across the suffix.

## Conditional arithmetic

Assume honest modular operations, matching keys, no centered wrap,
REAL native64 FLEXIBLEAUTO composite degree one, HYBRID 54Q/20P with
27 towers per digit, noise scale one, no reduced noise. Require exact
scale words within 2^42(1±0.0001), and relative drift ≤d below for
both a_n²/(q_n a_(n-1)) at product rescales and
a_n h/(q_(m+1) a_m) at alignments (q_n the last Qn prime).
Require packed c error ≤e at every root. These are predicates, not
estimates from bit sizes or metadata checks.

Use the same conditional secret cap S=4096, coefficient noise cap 39,
centered rescale and unsigned ApproxModDown assumptions as `fd972854`.
Require product Q24/P ≤2^-140. At Q24,23,22 only one active digit:
lift coefficients <24 Q24, evaluation-key noise convolution divided
by P costs ≤24·39·N²·2^-140 in unscaled whole-root L2. Two P lifts
below 20P per coefficient cost ≤20N(1+S) by Parseval. Hence K below
per rotation, K/D per relinearization before drift, R per rescale
in **whole-root L2**, also bounding sup. No independence needed.

For the earlier cut take W,V,I exact to isolate local costs. W alignment
error consists of pointwise drift d|W| and one L2 remainder R. Multiply
by V, add relinearization, product drift and rescale. At Z the pointwise
drifts sum eightfold; the L2 errors sum at most √8 times their norms
by Cauchy–Schwarz on distinct indices. Each first-stage switch error
appears at four distinct indices, each second-stage at two and each
last-stage at one: total multiplier ≤2+2√2+4 <8.83. This gives `z0`
plus `8.83*k` for a candidate per-switch L2 cap k. At the later cut
instead let Z and I have arbitrary complex sup radii z and i. `end`
includes cross terms, both remaining branches' rescales, final switch
and rescale. All constants upward except scale floor D.

## Checkpoint-free reproduction

Run from repository root with `PYTHONPATH=python uv run --no-project
--with numpy --with msgpack python -B` and the following input. Profile
the existing interval replay at return to avoid a second clear program.

```python
import sys
from fractions import Fraction as F
import numpy as np
from examples.benchmarks import openfhe_fixed_upstream as u

s,b,key = u._generated_composition_operands()
candidate = u._checked_generated_candidate(s,b,key)
u._split_generated_candidate(candidate)
assert u._CLEAR_PLAN == 'b61ff17a2185da3335d0d5cb2d53d4db49a14e5f498b15ab744148b1025cbaf0'
seen = []
def inspect(frame,event,arg):
    if event != 'return' or frame.f_code is not u._program.__code__:
        return
    f = frame.f_locals
    if f['prefix'] is None:
        return
    ids = (2,103,125,126,133,137,138)
    assert [f['levels'][j] for j in ids] == [24,27,23,23,23,22,21]
    assert np.all(np.frombuffer(f['records'][137-3],'<f8',offset=6) == 1.9388229855976111)
    bounds = [F(float(np.max(np.abs(f['values'][j])))) for j in ids]
    I,T = (F(147,1000),20) if f['prefix']==4 else (F(1506,1000),2)
    assert all(x <= y for x,y in zip(bounds,[F(759,1000),2,I,2,2,T,1]))
    seen.append((f['prefix'],bounds))
sys.setprofile(inspect)
try:
    report,_ = u._replay_candidate(s,b,candidate.wire,candidate)
finally:
    sys.setprofile(None)
assert report['status']=='deterministic-slack' and [p for p,_ in seen]==[4,4,5,5,6,6]
N,S,D,d,e = 131072,4096,2**42*F(9999,10000),F(2,10**12),F(1,2**29)
K = (20*N*(1+S)+F(24*39*N*N,2**140))/D
R = N*(1+S)/(2*D)
g = 1+d
z0 = 8*(g*2*d+2*d)+F(2829,1000)*(g*(F(759,1000)*R+K/D)+R)
def end(z,i):
    def phase(I,T):
        t = g*8*((2+e)*z+2*e)+T*d+R
        a = g*i+I*d+R
        return g*(I*t+T*a+t*a+K/D)+d+R
    return max(phase(F(147,1000),20),phase(F(1506,1000),2))
def floor_cap(cost):
    low,high = 0,10**9
    while high-low>1:
        mid = (high+low)//2
        if cost(F(mid,10**12)) <= F(9,1000):
            low = mid
        else:
            high = mid
    assert cost(F(low,10**12)) <= F(9,1000) < cost(F(high,10**12))
    return low
early = lambda k: end(z0+F(883,100)*k,0)
print(floor_cap(lambda r:end(r,r)), floor_cap(lambda z:end(z,0)), floor_cap(early))
print(K*10**12//1, early(K)*10**12//1)
```

Results rounded down in units of 10^-12:

* **334254204** common Q23 sup radius for Z and I; **362071654**
  for Z if I is exact before alignment. The next unit fails each
  inequality. Keep prefill and decode separate: the largest T and
  largest I occur in different phases.
* **6596063** per physical rotation in whole-root L2 with exact
  W,V,I before alignment, retaining K for relinearizations. The
  available generic K is **2442246521**; substituting it gives an
  error allowance of **527248707602**, versus **9000000000**.

Before tracing W back through scores, tighten the Q23 rotation/reduction
bound or directly bound Z and I jointly. A smaller switch allowance must
leave room for nonzero input errors as well. Exceeding these thresholds
rejects only this inequality, not alternative transfers.
