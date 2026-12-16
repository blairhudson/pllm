# Seed 643: conditional value reduction → Q21

**Stop at the Q23 rotations.** Even granting exact weights, values and
reciprocal at their respective inputs, the generic HYBRID error allowance
is too large for this transfer. This is failure of a sufficient bound.
The 9/1000 target comes from the conditional
[projection transfer](q54_projection_bound.md). No runtime error,
authentication, trained-domain or admission conclusion follows.

## Cut and indexing

Use `b32bf1cd7a683d51fbfc4a22a153a950d8c1f2d1`, generated 4/1/1,
OpenFHE `b59e1f291965f14fbee5172cd83a20f5b856204f`, and the pinned clear
wire checked by the experiment. Compare mathematical decryption to the
exact clear program enclosed by `_replay_candidate`. With N=131072,
index odd roots by exponent ±5^j mod 2N, j=0..65535. Sparse clear slots
repeat at j mod 4096 (stride 16 in coefficients); include both signs,
all 16 replicas and both 2048-slot halves. Positive rotation h reads
j+h mod 65536 on the same sign. Errors need not repeat. In each 32-slot
feature plane lane 4d+r has token (d+r) mod 8. The eight-term window
starting there can cross a feature or replica boundary. Never fold it
back into the starting plane or discard inactive rows.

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
scale words within 2^42(1±0.0001), and relative drift ≤d=2e-12 for
both a_n²/(q_n a_(n-1)) at product rescales and
a_n h/(q_(m+1) a_m) at alignments (q_n the last Qn prime).
Require packed c error ≤e=2^-29 at every root. These are predicates,
not estimates from bit sizes or metadata checks.

Use the same conditional secret cap S=4096, coefficient noise cap 39,
centered rescale and unsigned ApproxModDown assumptions as the projection
bound. Require product Q24/P ≤2^-140. At Q24,23,22 only one active digit:
lift coefficients <24 Q24, evaluation-key noise convolution divided
by P costs ≤24·39·N²·2^-140 in unscaled whole-root L2. Two P lifts
below 20P per coefficient cost ≤20N(1+S) by Parseval. Hence K per
rotation, K/D per relinearization before drift, R per rescale, all in
**whole-root L2**, also bounding sup. No independence needed.

For the earlier cut take W,V,I exact to isolate local costs. W alignment
error consists of pointwise drift d|W| and one L2 remainder R. Multiply
by V, add relinearization, product drift and rescale. At Z the pointwise
drifts sum eightfold; the L2 errors sum at most √8 times their norms
by Cauchy–Schwarz on distinct indices. Each first-stage switch error
appears at four distinct indices, each second-stage at two and each
last-stage at one: total multiplier ≤2+2√2+4 <8.83. This gives `z0`
plus `8.83*k` for a candidate per-switch L2 cap k. At the later cut
instead let Z and I have arbitrary complex sup radii z and i. The
end transfer includes cross terms, both remaining branches' rescales,
final switch and rescale.

## Checkpoint-free reproduction

Run from the repository root:

```sh
PYTHONPATH=python uv run --no-project --with numpy --with msgpack \
  python -B -m examples.benchmarks.openfhe_q54_error_bound
```

The experiment observes the existing clear interval replay at return. It
checks the serialized suffix against the audited source schedule, enumerates
physical switch fanout separately from replay, and checks root rotation
against multiplication of odd exponents for both signs and all replicas.
The exact transfer uses rational bounds and keeps prefill and decode distinct.

Results rounded down in units of 10^-12:

* **334254204** common Q23 sup radius for Z and I; **362071654**
  for Z if I is exact before alignment. The next unit fails each
  inequality. The largest T and largest I occur in different phases.
* **6596063** per physical rotation in whole-root L2 with exact
  W,V,I before alignment, retaining K for relinearizations. The
  available generic K is **2442246521**; substituting it gives an
  error allowance of **527248707602**, versus **9000000000**.

## Bias-aware discriminator (modeled hypotheses)

At each odd root let `r` be the absolute least residue of its exponent
modulo `2N`. Additionally assume:

* The actual matching secret satisfies `|s(root)| <= min(400*r, 1500)`
  at every root, with the evaluation/permutation convention used by the
  switches. This shape is a predicate on the key in use. A successful
  `S=4096` check, or the sampler event in the projection derivation, does
  not establish it.
* For **both actual** unsigned P lifts of **every physical switch** in
  this reduction, divide each coefficient by P, then subtract 10 from
  every coefficient. The centered polynomial has root sup at most `C`
  (first test `C=5000`). These are assertions about the lifts subtracted
  by the actual `ApproxModDown`, after the audited automorphisms. No
  samples, iid lift hypothesis, or independence across switches or
  components is assumed; adaptive reuse of a key would not justify
  such a model.

For the bias term, `|sum_{k=0}^{N-1} root^k| = csc(pi*r/(2N))`. Its
integer upper bound is `ceil(c*N/r)` with `c=637/1000` for `r<=1024`
(use `sin(x)>=x-x^3/6` and `3.14159<pi<22/7`), and `c=1` elsewhere
(use `sin(x)>=2*x/pi`). Multiply by `10*(1+min(400*r,1500))`.
Switch errors propagate to offsets `0,4,...,24` with multiplicities
`[3,2,2,1,2,1,1]`; after applying these rotations the maximum summed bias
is `1008668620` at exponents `±1`. Sum the remaining 12 terms with
`1501*C + 24*39*N^2/2^140` each and divide by `D`. Retain generic
relinearization and rescale bounds with `S=1500`; eight distinct same-sign
source roots contribute at most `sqrt(8)/sqrt(2)=2` times whole-root L2
by conjugacy.

With exact W, V, I, `C=5000` gives `Z < 0.000328541` and a Q21
allowance `< 0.008017475`. At the same exact-input cut the last integer
`C` satisfying `0.009` is **14955**; with a stricter `0.0085` cut it is
**9889**, leaving `0.0005` at the output to investigate upstream error.
This gap is not itself a W, V or I radius. The next integer fails each
respective inequality.

### Can a verified lift bound be obtained?

The generic coefficient envelope alone cannot imply either ceiling: it
allows all normalized coefficients equal to 19, for example. Subtracting
10 leaves root magnitude `9*csc(pi/(2N))` at exponent 1. This example
separates the inequalities without claiming those coefficients occur in
an actual switch.

A candidate lawful source is evaluator-local verification: recover each
unsigned lift using the actual `ApproxSwitchCRTBasis` sum from the
evaluator's ordered P residues (a centered CRT representative is not the
lift), then bound the centered all-root sup with a directed transform.
Direct checking needs up to 84 degree-131072 transforms for this cut
(six head invocations × seven physical switches × two components).
Compare a verified maximum against **9889** for the reserved cut; a
verified lower bound above **14955** rules out the integer-cap model even
with exact inputs. Measure transform cost before proposing this as
practical. The evaluator need not receive the secret; its owner must
establish the separate root-shaped norm predicate. Raw operands, lifts
and secret coefficients need not cross roles. Any result used by another
party still needs independent verification and binding to the actual
operation and execution. This experiment establishes neither such a
verified source nor its runtime cost.

Actual encoder/scale checks, ordered basis and no-wrap checks, the
secret and lift predicates, nonzero upstream radii and independent
execution verification remain open. No protected proof is emitted.

### Second-component-only discriminator (checkpoint-free)

Keep the bias and secret shape above. Split `1501*C` into `C0 + 1500*C1`.
For component zero each centered coefficient is in `[-10,10)`, so the
triangle inequality gives `C0=10N` for free. This leaves **42** proposed
all-root lift checks instead of 84. With exact W,V,I the rational transfer
at `C1=5000` gives Q21 error `<0.00810333`. The inclusive integer ceilings
are **14091** for 0.009 and **9021** for 0.0085; 14092 and 9022 respectively
fail the sufficient inequality. This stricter test can reject where the
two-transform test fits. At 0.009 the conditional projection still leaves
at least `0.000011681750` L2 of the 0.001 budget in every replay row.

Check the underlying sign and division identity independently in
`Z[X]/(X^4+1)` with Q=17·41, P=73·89. Write L for the unsigned Q lift,
`b=P*t+e-a*s`, and σ for substitution by X⁵. Take U,V as the unsigned P
lifts of `σ(L*b), σ(L*a)` respectively. Subtracting `σ(L*t)` from the
combined tower result with secret `σ(s)` gives, modulo Q,

```text
[σ(L*e) - U - V*σ(s)] / P.
```

The toy oracle checks exact divisibility and centered headroom against
direct modular tower division. It bounds the noise by `4·2Q·4·max|e_i|`
and each lift by `4P` plus its centered root cap (subtract P per
coefficient for two primes), weighting V by `||s||₁=3`. Squared root
magnitudes are `A ± √2 B`, so integer comparisons check all roots,
including equality and adjacent failures. All 30 cases passed (noise
−39/0/+39, both secret signs, five digit inputs). Nearest division changed
the combined result in all 30; lifting before permutation changed the lift
pair in all 30. Odd moduli have no half ties; both sides were checked.

```sh
/usr/bin/time -l python3 -B -m examples.benchmarks.openfhe_q54_switch_oracle
PYTHONPATH=python OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
  uv run --offline --no-project --with numpy --with msgpack /usr/bin/time -l \
  python -B -m examples.benchmarks.openfhe_q54_error_bound
```

Local macOS wall time / peak RSS bytes: toy 0.02 s / 18,202,624;
generated clear replay and modeled bounds 0.98 s / 662,814,720.
Neither measures a directed transform or authenticates an OpenFHE key epoch.

### Standalone integer lift enclosure

`openfhe_q54_lift_bound` streams canonical coefficient residues in pinned
P-tower order. With `S=2^50`, each residue contributes
`floor(S*((r*inverse(P/p) mod p)/p))`; subtract `10S` once after summing
the 20 contributions. Each exact centered coefficient lies in `[-10,10)`
and each starting error is less than 20 in Q50 units.

Bit reversal groups the recursively split even and odd polynomials.
At width `w`, the two halves have the same evaluations at the squares
of the odd `4w`-th roots; evaluating the parent gives
`A ± exp(iπ(2j+1)/(2w))*B` for `0 <= j < w`. Half-angle square roots
with outward integer endpoints enclose twiddles in Q80; each component
must lie in one Q50 floor cell. The complex product floors each
component once after combining its terms.

The exact partial `B` has magnitude at most `10w`. If its error is
at most `E < S` in Q50 units, then `|Bapprox| <= 10w+1` in unscaled
units. Twiddle quantization contributes at most `2(10w+1)` Q50 units,
product flooring at most 2, and the two incoming errors at most `2E`
because the exact twiddle has unit modulus. Thus `E` starts at 20 and
updates to `2E+2(10w+1)+2`, ending at 25,427,964 after 17 stages.
For the maximum approximate squared magnitude, use floor/ceiling
integer square roots and subtract/add `E` (clamp the lower bound to
zero). Upper bound `<= 14091S` fits; lower bound `> 14091S` is a
definite rejection; overlap is an unresolved refusal. Degree-four
checks use the exact switch oracle for CRT lift and root predicates,
and check root signs/order, inclusive equality, the adjacent rejected
Q50 unit, and overlap.

```sh
/usr/bin/time -l /usr/bin/timeout -k 10 600 python3 -B -m examples.benchmarks.openfhe_q54_lift_bound
```

One local macOS run processed 42 degree-131072 synthetic streams,
`Random(643+j)` one at a time: **45.06 s wall, 67,584,000 B peak RSS**.
Maximum root magnitude enclosed by
`[1921408088306543982, 1921408088357399911] / 1125899906842624`
(about 1706.55); 42 fit, zero definite rejections, zero unresolved
refusals. These samples measure standalone CPU cost. Transfer costs,
runtime resource overlap and the actual second lift still require
separate evidence.

### Public context regression

After pinned generated-plan parsing, `check_q54_generated_parser` compares
the fixture's ordered Q/P primes and roots to a golden digest derived from
`b59e1f29`'s prime generation and least primitive roots. It checks the
extended, partitioned and active HYBRID bases, public CKKS/noise settings,
cut and clear multiplier literals, exact modulus-product inequalities, and
exact binary64 scale-window and drift inequalities. For the two alignments
it reads rounded `h` from OpenFHE's scalar encoder using an unallocated
metadata-only operand. Swapped limbs and one-unit rounding drift must fail.

Run a freshly linked fixture with the existing pinned generated inputs:

```sh
/usr/bin/timeout -k 10 600 "$run/q54-parser" check_q54_generated_parser \
  "$run/inputs/provider.plan" "$run/inputs/client.fixture"
```

These checks cover the fixture's public parameters only. Active basis/key
binding, all-root encoding error, centered no-wrap, secret and sampled noise
caps, the actual second lift (`C1`), upstream radii and independent execution
verification remain open.

The one linked attempt at frozen `489866d8ceae9ae7665ca2c82359ce067531666b`
built successfully with serial native64 OpenFHE (487,227,392 B sampled
aggregate peak RSS, normal pressure, zero swap growth). Clang warned about
C++20 structured-binding captures in the C++17 build. The parser emitted
zero stdout bytes and died with `SIGSEGV` (wait status `-11`; supervisor
exit `1`), so no complete public-parameter PASS or terminal resource report
was accepted. The crash report locates `CiphertextImpl<DCRTPoly>::SetLevel`:
its CKKS specialization reads the first element before the fixture has
attached the public basis. Anchored reap, group absence and monitor join
were acknowledged; scratch was empty and source, binary, map and generated
input pins matched after retirement. No retry was made.

After attaching the basis before `SetLevel`, the freshly linked parser at
frozen `57eb43013f9b799827db4e71ff7f4e69c2f88e7a` built with GNU++17 and
no warnings. Its single no-key run exited zero with exactly
`PASS check_q54_generated_parser`, LF, then EOF. The run passed the generated
input and public context gates above, including both rounded `h` values and
the swapped-limb and one-unit rounding refusals. Build/run sampled aggregate
peak RSS was 486,768,640 / 813,694,976 B, minimum available memory was
14,272,151,552 / 13,989,838,848 B, pressure stayed normal, and neither swap
counter grew. Anchored reap, group absence, monitor join and terminal
acceptance passed. Detached source, executable, link map, input digests,
input modes/sizes and empty private scratch were verified after retirement.
This qualifies the generated public-parameter fixture; live key-switch
error remains unverified.

### Public Q23P20 acquisition regression

The single local build at clean detached `a1d4778466da0e432c84cda74c1b0c3ac23e4e17`
used the documented GNU++17 fixture command, pinned static native64 OpenFHE
1.6.1, and a 600-second timeout. It exited `0` without warnings. The fixture
SHA-256 was `73f7320faa7abe3a058980b35a2bb304503be3f30d973da0a067d3985a8f334e`.
The single supervised run with the existing pinned generated inputs exited
`0` (supervisor also `0`) and emitted exactly `PASS check_q54_generated_parser`,
LF, then EOF.

The linked run checked the ordered Q23P20 basis and all 2,621,440 synthetic P
words against the signed coefficient scatter for index 625 at prefill step
124 (SSA126→127, Rotate +4, level 31). Basis order, sign, pre-permutation,
mock site/epoch/plan, component and replay refusal checks passed.
Build/run sampled aggregate peak RSS was 486,785,024 / 918,011,904 B;
minimum available memory was 14,583,218,176 / 13,976,682,496 B.
Pressure was normal, and both swap-used and swapout growth were zero.
Owned process groups retired, the monitor joined, and the executable and
input hashes matched after the run. The detached source remained clean and
private execution scratch was empty. This qualifies the public fixture with
mock binding; live operand identity and live key-switch error remain open.

### Same-operand parity: stop at generated admission integration

At `44e4e5e0`, the generated launcher prepares the fixture, candidate and
reference before `_run_generated_q54_roles` starts resource supervision.
It only routes `--generated-q54-v1`. The shared prepare/roles/assessment
scope introduced by `dadd45ab`, and the current full/fresh-tail selector
and admission domains at `3a91c735`, are on the other branch. Adding a
launchable parity arm here would either use the older supervision boundary
or require bringing over those shared contracts. Stop before adding a
selector, ABI change or live evaluator hook.

Source review of pinned OpenFHE `b59e1f29` found no operation-order
disagreement: `EvalRotate`'s HYBRID core and the extended path both add
`P*c0` on Q, apply the same automorphism, then run `ApproxModDown`.
`CloneEmpty` preserves context, tag, slots, encoding, level, hop count,
noise degree, both scales and metadata. The eventual check must use the
actual const left at prefill phase/group/head 0/0/0, step 124, SSA126→127,
substep 0, Rotate +4/index 625, Q23/level 31, before scale canonicalization.
It must stage ordinary `EvalRotate`, create fresh single-digit Q23P20
precomputation from that left, call `EvalFastRotationExt` with
`addFirst=true`, retire digits, validate the extended pair, `KeySwitchDown`,
then retire the extended owner. Check ordered basis, shape and metadata,
including scale bits and empty metadata map, and compare all 6,029,312
canonical Q words across both components. Continue with the ordinary
output only after parity. Shared OpenFHE primitives limit what such a
comparison can establish; it cannot independently certify live `C1`.

Integration points on the modern base:

- `examples/benchmarks/openfhe_fixed_upstream.py` and
  `examples/benchmarks/openfhe_refresh_roles.py`: admit and charge one
  explicit full-fixture-only mode before preparation, preserve the default,
  and keep parity mutually exclusive with fresh-tail modes. Preserve
  existing admission bytes `0x01` (full), `0x02` (fresh tail), `0x03`
  (fresh diagnostics) and `0x04` (balanced fresh diagnostics). Keep both
  exact exits and private publication under the shared supervisor.
- `benchmarks/native/openfhe_refresh/src/main.rs` and `provider_probe.cpp`:
  route the mode to both roles and give it its own admission/session and
  reply domain with the same full plan and fixture pins. Thread one
  spent-on-entry claim from `GeneratedQ54Prefix` through
  `evaluate_packed_block` to `evaluate_packed_plan`, tied to the verified
  source frame digest, exact context and Attention key owner/tag. Missing,
  replayed, mismatched or late-failed claims must refuse before reply
  publication. Export no intermediate values.
- `tests/test_openfhe_fixed_upstream.py`, the Rust role-shape tests in
  `src/main.rs`, and `q54_parser_test.cpp`: cover quote/selector isolation,
  default transcript stability, wrong-frame/site and replay refusal,
  mismatch and late-fault publication refusal. Preserve the public
  Q23P20 acquisition fixture from this branch during integration.

The overlap estimate keeps the ordinary Q23 pair in its existing charge.
The additional budget is 256 MiB before margin: 43 MiB digit, 86 MiB
extended pair, 43 MiB zero-padded addend and 23 MiB product can overlap
in the extended call; permutation and later down-switch need separate
scratch accounting within the increment. Charging it against full
evaluation overlap increases the estimate from 7,893,621,700 B to
8,229,166,020 B, leaving 360,768,572 B below the 8 GiB sampled cap.
The modeled launch floor is 9,370,016,708 B with the existing reserve and
64 MiB spool-cache allowance. Keep the 1 GiB ongoing floor, zero swap
growth, 3 GiB scratch floor and 2,700-second deadline. The full-arm
historical peak was 5,850,202,112 B (`ea425dec`); the balanced
fresh-tail peak was 4,213,555,200 B (`33756974`) and omits the attention
site. Neither measures parity overlap, allocator residency, missed sample
peaks or added runtime. Thirteen checkpoint-free generated wire and pin
checks passed; no encrypted parity run took place.

### Same-operand parity: generated selector definition

Merge `af0b367e` retains both histories through `33756974`. The merged
parser retains the full parameter and acquisition checks and the modern
reply/descriptor checks. Before changes to the selectors, all 230
checkpoint-free fixed-upstream and fresh-tail tests passed.

The opt-in `--generated-q54-rotation-parity-probe` uses the full-fixture
pins and request geometry, admission byte `0x05`, and distinct epoch and
reply domains. The claim is created after verifying the prefill source
frame, consumed before validation at the pinned invocation, and checked
before any tail reply can be staged. The ordinary result continues
through the existing plan after the parity comparison. The retained
terminal report can mark `same_operand_rotation_parity` only after both
exact role exits, EOF, scratch cleanup, and supervised publication.
It keeps the separate full-request numeric verdict.

The no-key parser defines controls for old-mode refusal, frame/head
drift, burn and replay, missing completion, last-word mismatch, matched
noncanonical words and scale-bit drift. All 260 checkpoint-free
fixed-upstream and fresh-tail tests passed. Python fakes exercise the new
launch charge, full-fixture role shape, and suppression on role failure,
late terminal veto and scratch cleanup failure. The exact toy switch
oracle still passes its 30 cases. The overlap and launch figures above
remain modeled.

For a separately authorized ordinary native run, use the same pinned
full-role inputs with freshly reviewed artifacts and empty private
scratch:

```sh
"$PYTHON_BIN" -Bs -m examples.benchmarks.openfhe_fixed_upstream \
  --generated-q54-rotation-parity-probe "$REVIEWED_PROBE" \
  --provider-plan "$run/inputs/provider.plan" \
  --client-fixture "$run/inputs/client.fixture" --scratch "$PRIVATE_SCRATCH"
```

Native compilation, the linked no-key controls, encrypted parity, and
resource fit of the new arm remain unverified.

### Clear bound replay after the parity change

The replay's mathematical source pins cover the updated packed-plan and
packed-block evaluators, the delegated parity rotation and its local
checks, and the Attention key-owner guard. Selector 1 supplies no parity
claim: the loop still visits the same SSA steps in order, uses the same
`EvalRotate` calls and physical fanout, and keeps the same CKKS state checks,
rescale, packing, and projection. The public parameters and full-fixture
pins are unchanged. Selector 5 additionally checks the same operand at
one prefill site; on success it returns the ordinary `EvalRotate` result
and discards the alternative. The numerical transfer therefore still
counts only rotations feeding the ordinary value path.

With all eight source regions matching, the documented replay reproduced
the pinned clear wire, the same six row margins (minimum `11681750` in
units of `10^-12`), and the same conditional ceilings: `14955/9889` for
both lifts and `14091/9021` for `C1` with `C0=10N`, at the `0.009/0.0085`
cuts, respectively. The toy switch oracle passed all 30 cases; the public
integer lift benchmark reproduced 42 fits with no rejection or unresolved
refusal. These checks leave the live assumptions and proof obligations
unchanged.

### Local native parity qualification

One staged qualification ran from clean detached
`ade70be7244431552868ed74ac4602d52738ec7d` with pinned serial native64
OpenFHE 1.6.1. Release CMake and locked offline Rust 1.85.1 Release `-j1`
builds exited zero. The Cargo-reported test artifact
`pllm_openfhe_refresh_probe-96fb83a4801b0535` passed the exact
`generated_q54_role_tests::only_exact_role_shapes_are_accepted` test.
The separately linked fixture passed `check_q54_generated_parser` with
both pinned mode-0400 inputs and `check_generated_q54_reply_retirement`
without inputs. Both emitted their exact `PASS <selector>` line, LF and
EOF, and retired under the supervisor. Sampled peaks were 910,491,648 and
599,736,320 bytes, respectively, with no swap growth.

The single full-fixture `--generated-q54-rotation-parity-probe` draw
published `same_operand_rotation_parity: true` in 1,350.88 s with the
2,700 s deadline. Report acceptance required both exact zero role exits,
EOF and retirement. The supervisor reported no failure or cleanup error;
the post-run scan found no matching process, scratch was empty, and
source, executable and input pins held.

At the 9,370,016,708-byte launch floor, 1 GiB ongoing reserve, 8 GiB
sampled RSS ceiling and 3 GiB scratch floor, observed pressure stayed
normal and both swap growth counters were zero. Sampled aggregate RSS
peaked at 5,684,740,096 bytes, leaving 2,905,194,496 bytes below the cap.
Minimum sampled availability was 12,318,457,856 bytes, leaving
11,244,716,032 bytes above the ongoing reserve. These are sampled
measurements for this draw.

The independent 24,576-slot verdict was `numeric_pass: false`. RMS and
padding missed in all three phases; MLP passed in all three. Maximum RMS
relative L2 was `2.391551271696057e-7` against `1e-7`; maximum MLP
absolute error was `1.4298872847481187e-6` against `5e-5`. No second draw
was made. The one-site ciphertext equality does not certify live
key-switch error or the actual lift and secret bounds.

### Full-fixture fourfold mitigation

The generated-only `--generated-q54-fourfold-probe` uses admission
selector 6 and a separate epoch and reply transcript. It authenticates
the original full provider and client fixtures before applying exact
fourfold scaling to O and the independently encoded skip. The residual
RMS omits two initial doublings and remaps both the square and final
numerator to the same operand; pre64, epsilon and gamma stay in place.
The sealed residual skip carries the fourfold factor into the tail.
The MLP uses fourfold up weights and the original folded down weights.
Only the private MLP decode and its estimated real-slot noise proxy are
divided by four. The six-decode schedule and semantic oracle are
unchanged. This selector cannot be combined with rotation parity.

Checkpoint-free rounded replay passed the original gates on all 24,576
terminal slots: maximum active RMS relative L2 `1.700813e-8`, maximum MLP
absolute error `3.579909e-8`, and zero clear padding. The O, skip, up and
folded down coefficient maxima were `2^-12`, `2^-4`, `2^-3` and
`2^-4`, respectively. Lane poison and skip controls passed across all
three phases. Modeled peak increased from 7,893,621,700 to 7,904,445,740
bytes, including the clear replay, slot and diagnostic allowances. The
9,219,061,234-byte launch floor and 8 GiB sampled RSS cap are unchanged.
Mocked role tests covered EOF, exit and retirement failures; publication
tests covered scratch and terminal vetoes. Diagnostics reuse the private
six terminal decodes and publish only existing error summaries.

The default bound replay reproduced the pinned clear wire and conditional
ceilings `14091/9021`; the 30-case exact switch oracle also passed.

#### Single local encrypted full-fixture draw

At clean detached `58fbc07e56e0668eab43b395e9cf44e2e77774a2`, serial Release
CMake 3.31.10 against pinned OpenFHE 1.6.1 and locked offline Release Cargo
`-j1` with Rust/Cargo 1.85.1 passed. The Cargo-reported test executable passed
`generated_q54_role_tests::only_exact_role_shapes_are_accepted --exact`.
The separately linked parser and reply-retirement controls both exited zero
with exact `PASS <selector>\n` then EOF and clean retirement; only the parser
took the two original mode-0400 full inputs. The full run used
`--generated-q54-fourfold-probe` with those same pins and `--timeout 2700`.
The probe SHA-256 was
`dee663befa63125839004905123ab9b704c13641f0efdca906199af6ce3a3b23`.

**Resource and custody: pass.** Preparation took 0.946 s and measured work
plus assessment took 1,297.937 s. Under the unchanged 9,219,061,234 B launch
floor, 1 GiB ongoing floor, 8 GiB sampled RSS cap and 3 GiB scratch floor,
peak sampled aggregate RSS was 5,925,928,960 B and minimum sampled
availability was 12,911,788,032 B. Pressure stayed normal and both swap
counters were flat. Both roles exited zero with exact result EOF, clean
retirement and no cleanup errors. Scratch was empty, no probe processes
remained, and source, parser, probe and both input pins matched after the
run. The aggregate report is `target/q54-fourfold.OgSGsRS8/fourfold-report.json`.

**Numeric: pass.** All 24,576 terminal slots were finite and checked
(8,192 per phase). All six active RMS rows, both padding gates in each
phase, and all three all-slot MLP gates passed.

| Phase (prefix, rows) | Active RMS relative L2 (limit `1e-7`) | RMS padding max (limit `1e-7`) | MLP padding max (limit `1e-7`) | All-slot MLP max error (limit `5e-5`) |
| --- | --- | ---: | ---: | ---: |
| (4, 4) | 4.05458e-8, 4.09780e-8, 3.93069e-8, 4.69929e-8 | 8.93133e-8 | 5.14792e-8 | 5.48656e-8 |
| (5, 1) | 4.22007e-8 | 9.33315e-8 | 3.96659e-8 | 4.65994e-8 |
| (6, 1) | 3.78399e-8 | 9.59775e-8 | 4.30245e-8 | 5.04509e-8 |

All three RMS terminals were level 44 at scale `4398263727885.797`, with
log error 17 and estimated real-slot RMS `2.10734e-8`. All three MLP
terminals were level 52 at scale `4398312280927.176`, with log error 18
and estimated real-slot RMS `1.05367e-8` after the divide by four. The six
aggregate diagnostics measured padding RMS against clear replay:

| Prefix | Terminal | Inactive neighbors | Columns 4–31 |
| --- | --- | ---: | ---: |
| 4 | RMS | — | 2.51506e-8 |
| 4 | MLP | — | 1.37743e-8 |
| 5 | RMS | 2.55243e-8 | 2.47060e-8 |
| 5 | MLP | 1.10332e-8 | 1.11374e-8 |
| 6 | RMS | 2.73245e-8 | 2.62941e-8 |
| 6 | MLP | 1.12278e-8 | 1.12389e-8 |

The earlier unmitigated full-fixture parity draw missed RMS and padding in
all phases, with worst RMS relative L2 `2.39155e-7`. The
[unmitigated fresh tail](q54_custody_test.md#first-complete-encrypted-fresh-tail-control)
passed active RMS but missed MLP padding in all phases; its diagnostic draw
estimated real-slot RMS of `2.634e-9` for RMS and `4.215e-8` for MLP.
The [balanced fresh tail](q54_custody_test.md#balanced-mlp-completed-generated-native-qualification)
passed all gates and had the same effective MLP real-slot RMS proxy as the
fourfold full draw. These are separate generated draws. The full-fixture
pass leaves `4.02e-9` of headroom at the worst RMS padding point; it does
not establish repeatability, isolate a noise source, or certify live
key-switch error.

#### Fresh-key repeat stopped on numeric miss

Exactly **one of up to three additional draws** was attempted. It reused
the retained `58fbc07e` probe and original mode-0400 full inputs, with
fresh roles and keys and separate private scratch. No rebuild or linked
control rerun. The report is
`target/q54-fourfold-repeat.XcVMYgh8/draw-1.json`.

**Numeric: miss.** All 24,576 slots were checked. The active RMS row and
RMS padding missed at prefixes 5 and 6. All MLP gates and MLP padding
passed. The series stopped at this first miss; draws 2 and 3 did not start.

| Phase (prefix, rows) | Max active RMS relative L2 (limit `1e-7`) | RMS padding max (limit `1e-7`) | MLP padding max (limit `1e-7`) | All-slot MLP max error (limit `5e-5`) |
| --- | ---: | ---: | ---: | ---: |
| (4, 4) | 6.59659e-8 | 6.11183e-8 | 5.14926e-8 | 3.18132e-7 |
| (5, 1) | **1.82884e-7** | **1.21895e-7** | 4.27214e-8 | 3.42198e-7 |
| (6, 1) | **1.80888e-7** | **1.09936e-7** | 4.80854e-8 | 3.22620e-7 |

The six aggregate diagnostics passed validation. All RMS terminals kept
level 44, `L=17` and estimated real-slot RMS `2.10734e-8`; all MLP terminals
kept level 52, `L=18` and the divided real-slot estimate `1.05367e-8`.
The actual scales matched the initial draw. Padding RMS against clear replay:

| Prefix | Terminal | Inactive neighbors | Columns 4–31 |
| --- | --- | ---: | ---: |
| 4 | RMS | — | 1.58203e-8 |
| 4 | MLP | — | 1.28358e-8 |
| 5 | RMS | 2.68686e-8 | 2.89442e-8 |
| 5 | MLP | 1.21609e-8 | 1.22853e-8 |
| 6 | RMS | 2.95421e-8 | 2.74244e-8 |
| 6 | MLP | 1.28050e-8 | 1.21413e-8 |

**Resource and custody: pass.** Preparation took 0.917 s; measured work
plus assessment took 1,310.362 s within the unchanged 2,700 s deadline.
Peak sampled aggregate RSS was 5,719,506,944 B and minimum sampled
availability was 13,027,770,368 B under the original launch, ongoing,
RSS and scratch limits. Pressure stayed normal and both swap counters
were flat. Both roles exited zero with exact result EOF. Retirement and
cleanup passed, scratch was empty, no probe processes remained, and the
source, probe and input pins held. The initial pass did not repeat;
unchanged terminal `L` values do not identify the source of the RMS miss.

#### Early value scaling: generated CPU/source candidate

`--generated-q54-early-value-probe` selects role selector 7
(`--generated-q54-early-value-v1`). It requires the original full plan and
fixture pins and fourfold diagnostics, excludes rotation parity, and uses
separate admission, epoch, and private reply bindings. Modes 1–6 retain
their existing bindings and behavior.

After authenticating the full plan, the evaluator checks the original
SSA126–138 value suffix and use counts. It moves the three exact self-adds
to SSA127–129 and uses the original 4/8/16 reduction at SSA130–136. The
rewrite counts both edges of each self-add and reruns packed liveness
admission. SSA126 and SSA137–138 stay intact, including packed `c`, the
reciprocal operand, and the downstream O mask. There are still seven physical
`+4` switches, no new keys or rescales, and the same Q23 → Q22 → Q21 path
with the original scale, depth, fourfold RMS/tail transforms and oracle.

For a fixed additive error at each of the seven switch outputs, the later
doubles in mode 6 weight each routed copy by eight. The moved doubles in
mode 7 weight those copies by one; the same switch groups still fan out to
four, two and one distinct offsets respectively. The transfer of error
already present in SSA126 is unchanged: eight times the same sum over
offsets 0, 4, …, 28. Downstream injection sites and their operation-level
weights are unchanged, including the private terminal decodes. Actual
switch errors can change with the operand; this comparison supplies neither
an eightfold bound on them nor an explanation of the observed RMS miss.

Both heads at each prefix (4, 5 and 6) passed rounded clear replay, with
all 24,576 terminal words bit-identical to mode 6 and exact zero padding.
Outward interval magnitudes over both heads and all slots were:

| Prefix | SSA127–136 | SSA137 | SSA138 |
| --- | ---: | ---: | ---: |
| 4 | <10 | <20 | <0.759 |
| 5 or 6 | <1 | <2 | <0.362 |

Signed tags spanning both packed halves checked full-slot cyclic wrap
against independent explicit indexing; row-lane poison left the active O
mask unchanged. These are clear-fixture checks, not CKKS no-wrap evidence.
The attention liveness peak stays at 402 towers, or 445 with resident K/V
held, before the existing extra co-owner charge. Reserve an additional
2 MiB of payload workspace for replay and admission (492,482-byte program
per phase and 192 KiB of retained baseline terminals), or 2.5 MiB with
margin. Estimated peak is 7,907,067,180 B; the launch floor remains
9,219,061,234 B and sampled RSS cap remains 8 GiB. Report scope identifies
the rewrite; it reuses the six existing private decodes and publishes
only aggregates through the existing retirement and publication gates.

The default mathematical replay still covers the original suffix;
its conditional integer `C1` ceilings remain 14,091 and 9,021.

#### One local encrypted early-value draw

Clean detached `5e443f6dea5381b529b12fa3b71c670e3fd6e706` passed the
serial Release CMake 3.31.10 build with pinned static OpenFHE 1.6.1,
locked offline Rust/Cargo 1.85.1 Release build and role-argument test,
and standalone linked no-key parser control. The parser exercised
selector 7's binding, epoch and reply separation, suffix/rotation/scalar/use
refusals, and empty evaluation-key registries. The encrypted draw reused
the retained probe (SHA-256
`e69f712082fa87971f0789e979d00415673fc4b2780b5e7fd29dfe2ddea96fff`)
and original mode-0400 full plan and fixture. It ran once with
`--generated-q54-early-value-probe`, `--timeout 2700`, fresh roles/keys,
and private scratch. No rebuild, control rerun, or selector-6 retry.
Aggregate report: `target/q54-early-value-draw.YMLRNCVR/early-value-report.json`.

**Resource and custody: pass.** Preparation took 1.347 s; measured work
and assessment took 1,317.261 s. Both roles exited zero with exact result
EOF, process-group retirement and clean supervisor handoff. Under the
unchanged 9,219,061,234 B launch floor, 1 GiB ongoing floor, 8 GiB sampled
RSS cap and 3 GiB scratch floor, peak sampled aggregate RSS was
5,384,060,928 B and minimum availability was 12,393,578,496 B. Pressure
stayed normal, both swap counters were flat, and cleanup errors were zero.
Scratch was empty, no probe process remained, and detached source, probe
and full input pins matched after the run.

**Numeric: pass.** All 24,576 terminal slots were finite and checked
(8,192 per phase). Every RMS row, RMS padding, MLP padding and all-slot MLP
gate passed against the unchanged oracle:

| Prefix | Active RMS relative L2 (limit `1e-7`) | RMS padding max (limit `1e-7`) | MLP padding max (limit `1e-7`) | All-slot MLP max error (limit `5e-5`) |
| --- | --- | ---: | ---: | ---: |
| 4 | 3.33726e-8, 4.03102e-8, 3.53028e-8, 3.93199e-8 | 5.04146e-8 | 2.12415e-8 | 4.98186e-8 |
| 5 | 3.41545e-8 | 3.92293e-8 | 1.64371e-8 | 2.76798e-8 |
| 6 | 3.18499e-8 | 2.67312e-8 | 1.55521e-8 | 3.99115e-8 |

Versus the two recorded mode-6 draws (first pass, then repeat miss),
mode 7 had lower maximum active RMS relative L2 and all-slot MLP error
at every prefix. RMS and MLP padding maxima and RMS were lower in every
nonempty padding split. Below, each cell is inactive-neighbor / columns
4–31 padding RMS, in units of `1e-8`; prefix 4 has no inactive neighbors.

| Prefix / terminal | Mode 6 first | Mode 6 repeat | Mode 7 |
| --- | ---: | ---: | ---: |
| 4 RMS | — / 2.515 | — / 1.582 | — / 1.191 |
| 5 RMS | 2.552 / 2.471 | 2.687 / 2.894 | 1.119 / 1.050 |
| 6 RMS | 2.732 / 2.629 | 2.954 / 2.742 | 0.833 / 0.824 |
| 4 MLP | — / 1.377 | — / 1.284 | — / 0.501 |
| 5 MLP | 1.103 / 1.114 | 1.216 / 1.229 | 0.443 / 0.453 |
| 6 MLP | 1.123 / 1.124 | 1.281 / 1.214 | 0.436 / 0.442 |

Against rounded clear replay, the signed parallel range and maximum
orthogonal relative L2 across the six active rows were:

| Terminal | Mode 6 first | Mode 6 repeat | Mode 7 |
| --- | --- | --- | --- |
| RMS | `[-3.63e-9, +2.34e-9]`; `4.65e-8` | `[-8.54e-9, +4.91e-9]`; `1.83e-7` | `[-2.57e-9, +3.26e-9]`; `3.80e-8` |
| MLP | `[-1.48e-7, +7.98e-8]`; `9.57e-7` | `[-3.64e-7, +5.90e-7]`; `5.41e-6` | `[-3.26e-8, +3.28e-8]`; `6.68e-7` |

Against ideal, RMS remained predominantly orthogonal: mode-7 maximum
orthogonal relative L2 was `4.03e-8` versus `4.68e-8` and `1.83e-7`;
signed parallel reached `+9.24e-9` versus `+8.41e-9` and `+1.09e-8`.
The six private decodes kept the same levels and scales as mode 6, while
all RMS log-error estimates fell from 17 to 16 and all MLP estimates
from 18 to 17. The corresponding real-slot RMS proxies halved to
`1.05367e-8` and `5.26836e-9` (MLP after divide by four).

This single fresh-key discriminator shows a passing draw with lower
orthogonal error and split padding than both prior draws. It does not
identify the cause of the mode-6 miss, establish repeatability or certify
the live `0.001` key-switch error bound.

#### Early-value repeat stopped on active RMS miss

One of up to three additional selector-7 draws was attempted, with fresh
roles and keys, a new mode-0700 scratch directory, and the same frozen
source, probe, Python environment and full inputs as the first draw.
The run used the same command and `--timeout 2700`. The first repeat
missed; draws 2 and 3 did not start. Selector 7 totals **one pass in two
attempts** (repeat series: zero passes in one attempt). Report:
`target/q54-early-value-repeat.xX0cKpj9/draw-1.json`.

**Resource and custody: pass.** Command and both roles exited zero with
exact result EOF, process-group retirement and supervisor acceptance.
Preparation took 1.361 s; measured work and assessment took 1,368.077 s.
Peak sampled aggregate RSS was 5,390,811,136 B and minimum availability
was 12,306,382,848 B under the same policy. Pressure stayed normal,
both swap counters were flat and there were no cleanup errors. Scratch
was empty and source, probe and input pins matched after retirement.

**Numeric: miss.** All 24,576 terminal slots were finite and checked.
Only the prefix-5 active RMS row missed. Both padding gates and the
all-slot MLP gate passed at every prefix.

| Prefix | Active RMS relative L2 (limit `1e-7`) | RMS padding max (limit `1e-7`) | MLP padding max (limit `1e-7`) | All-slot MLP max error (limit `5e-5`) |
| --- | --- | ---: | ---: | ---: |
| 4 | 4.16634e-8, 4.04978e-8, 3.44329e-8, 3.78180e-8 | 3.85536e-8 | 2.33824e-8 | 2.60487e-7 |
| 5 | **1.08452e-7** | 4.02060e-8 | 2.44176e-8 | 2.65529e-7 |
| 6 | 9.02461e-8 | 3.77159e-8 | 1.91131e-8 | 2.59937e-7 |

The six decode diagnostics kept selector 7's first-draw levels, scales
and log-error estimates (RMS 16, MLP 17). At the missed row, signed
parallel error versus ideal was `+1.50e-9` while orthogonal relative L2
was `1.08441e-7` (`1.07924e-7` against rounded clear replay).

Both selectors passed their first draw and missed their first repeat.
Selector 6's repeat missed active RMS and RMS padding at prefixes 5 and
6; selector 7's repeat missed only active RMS at prefix 5. Selector 7
had lower padding maxima than both selector-6 draws in every phase. Its
all-slot MLP error was between the two selector-6 draws in every phase,
and both selectors passed every MLP gate on both draws. These generated
results show that lower padding and unchanged decode diagnostics across
the selector-7 draws did not ensure active RMS repeatability. They do
not establish causality, trained qualification or the live `0.001`
key-switch error bound.

### Delayed value-product rescale: generated CPU contract

After the selector-7 stop, the CPU-only `delayed-product-rescale` replay
uses the original pinned full fixture, provider plan, and fourfold
scoring. It derives the contract from the original packed attention
schedule. SSA 126 holds the relinearized two-component product at Q24,
level 30, degree 2 and scale `a24²`. Three single +4 rotations and the
four +4 substeps of logical +16 preserve that state, as do the matching
adds at 128, 131 and 133. One reduction after 133 drops
`4398239711233`, returns Q23/level 31/degree 1, and rejoins 134–138.
The binary64 scale after the division equals nominal `a23`. Independent
reconstruction of the pinned OpenFHE Q primes, least roots and existing
P basis matched the parser's ordered Q+P digest `1a4047c1…f93d54`.

Pinned OpenFHE `b59e1f29` source supports this ordering:
`AdjustLevelsAndDepthToOneInPlace` aligns the multiplication inputs
before `EvalMultCore` sets degree 2 and multiplies their scales; the
evaluation-key overload merges the third element and leaves two.
`EvalAutomorphismCore` transforms and HYBRID-downswitches both elements
to the input Q basis and `CloneEmpty` preserves level, degree and scale.
Equal-state `EvalAddInPlace` takes the direct addition path.
`ModReduceInternalInPlace` calls `DropLastElementAndScale` on each
component; its centered residue subtraction is a real rounding step.

The clear replay checked six rows and all 24,576 terminal words, with
bitwise equality to the original fourfold replay and exact-zero
padding. Negative controls reject wrong limb count/order, component
count, degree, scale, physical switch order, early/missing/repeated
reduction and wrong selector or route. The logical attention quote is
402 towers in each phase against the unchanged cap of 430, assuming
ordinary SSA retirement. Holding K/V aliases instead takes 445 and is
rejected; the independent co-ownership estimate of 488 also exceeds
the cap.

The independent source-based memory audit (`ctx_3096f36740c5`) quotes
308/416 MiB rotation scratch, 390/416 MiB product scratch and
7,907,067,180 B combined after margin. These are conditional estimates
relying on existing retirement and context/cache charges. No measured
residency or memory admission is established. The selector-7 prefix-5
aggregate diagnostics do not localize the RMS error.

The independent rerun of
`/usr/bin/time -l python3 -IB target/q24-chain.LslaAc/chain.py`
took 0.95 s and peaked at 24,707,072 B. All 30 exact identities passed.
The synthetic two-component experiment found different rounded results
for early and delayed reduction, even though both have the same ideal
window. L1 error numerators over `D²` were 595,009,815 versus 11,621,528
for the negative input and 600,690,619 versus 13,196,400 for the positive
input. At `S=4096` the conditional late-reduction `E0` ceiling reproduced
as `0.003979824459` versus early generic `0.070407617613`; those figures
are not observed encrypted errors. The CPU selector has no native
dispatch. Selectors 6/7 and the parser route are unchanged. Encrypted
accuracy, live key-switch bounds and resource fit remain unqualified.

#### Standalone delayed-value parser admission

The new standalone fixture admits a parser-only `0x08` binding under a
separate epoch domain. It reuses the exact generated full plan and
client fixture pins, the 4/1/1 shape, shared operand order and fourfold
skip scaling. Each phase binds its operand pair digest, ordered basis,
physical event/state trace, and unchanged logical and conditional
resource limits. No encrypted role or private-reply output accepts
this selector. Each binding must pass before confirmation; wrong
mode/domain, phase, input, basis, scale/degree, event order, reduction
count and held K/V controls refuse before key or result handling.

The fixture checks the seven physical rotation records and three add
records through raw SSA 133, then checks one real public zero-polynomial
drop against the modeled Q23 basis, level, degree and pre-reset scale.
The rotation records do not execute an encrypted automorphism or key
switch. The shared liveness check charges raw SSA 133 at Q24 through its
last use as a conservative approximation; source-only reconstruction
still finds 402 towers normally and 445 with K/V held in each phase.

For separately authorized native validation, link the existing
standalone `q54-parser` from `q54_parser_test.cpp` and
`eval_key_ingress.cpp` with `-DPLLM_OPENFHE_Q54_REPLY_TEST`, C++17 and
the pinned unreduced-noise native64 OpenFHE 1.6.1 static libraries.
Run the new exact selector on the existing full-arm pins:

```sh
/usr/bin/timeout -k 10 600 "$run/q54-parser" check_generated_q54_delayed_value_parser \
  "$run/inputs/provider.plan" "$run/inputs/client.fixture"
```

Expected output is `PASS check_generated_q54_delayed_value_parser`
followed by LF and EOF. Source-only checks and 340 focused Python tests
passed before native validation.

The single supervised link and single parser check at clean, detached
`369bac7158ac89c2899c03771a9861ce41e368d4` both exited 0. Link command
(`src` is the frozen `benchmarks/native/openfhe_refresh` directory and
`inc="$install/include/openfhe"`):

```sh
/usr/bin/timeout -k 10 600 /usr/bin/xcrun clang++ -arch arm64 -O3 -DNDEBUG \
  -std=c++17 -DPLLM_OPENFHE_Q54_REPLY_TEST \
  -isystem "$inc" -isystem "$inc/core" -isystem "$inc/pke" -isystem "$inc/binfhe" \
  "$src/q54_parser_test.cpp" "$src/eval_key_ingress.cpp" \
  "$install/lib/libOPENFHEpke_static.a" "$install/lib/libOPENFHEbinfhe_static.a" \
  "$install/lib/libOPENFHEcore_static.a" -o "$run/q54-parser"
```

The pinned unreduced-noise native64 OpenFHE 1.6.1 link emitted no
warnings. The arm64 executable depended dynamically only on macOS
libc++ and libSystem; its SHA-256 was
`9110a701fd658e840b3f782446967ba6afcefff4e0aa10bbf720fd5c99079593`.
The selector above emitted exactly the expected line, LF, then EOF.
The existing full provider plan (107,584,483 B) and client fixture
(196,608 B) retained mode `0400` and their pinned hashes. Source and
executable pins matched after execution, scratch was empty, both
process groups retired, and both supervisor monitors joined without
cleanup errors.

| Local supervised operation | Peak sampled aggregate RSS (B) | Minimum sampled availability (B) |
| --- | ---: | ---: |
| C++17 link | 523,124,736 | 14,430,093,312 |
| Delayed-value parser | 758,972,416 | 14,183,661,568 |

Both passed the unchanged 9,219,061,234 B launch floor, 1 GiB ongoing
floor, 8 GiB sampled RSS cap and 3 GiB scratch disk floor with 100 ms
sampling. Build scratch started with 21,458,771,968 B free. Pressure
remained normal; observed swap-use and Mach swapout growth were both zero.
The real zero-polynomial drop verifies metadata and basis. Encrypted
rotation, accuracy and physical fit remain unverified.

#### Packed evaluator integration blocker

`evaluate_packed_plan` retires SSA references at their last use.
`evaluate_packed_block` must keep the resident K/V pair across both
head calls, and `GeneratedQ54Kv::retire_after_heads` seals or releases
it only after both calls finish. Moving the SSA references does not
release the block's references to the underlying ciphertexts. The
first call also holds the other Q43 query; the second holds the
Q20 output projection. Charging these existing owners to the delayed
schedule gives 445 towers with K/V alone, and 488 and 465 across the
two head calls, against 430. The 402-tower parser/CPU quote assumes
the SSA ledger can retire K/V at last use and cannot admit this block.

The packed evaluation hooks retain the existing rescale behavior.
Reusing them for delayed Q24 needs an independently reviewed
ownership schedule for the two heads and resident K/V, and a physical
overlap quote that charges any spill, replay or re-import. The existing
308/390 MiB scratch estimates give no credit for that work. A dormant
entry point without such a schedule would either always refuse the
generated block or accept it with uncharged owners. The CPU regression
checks refusal for both existing head ownership configurations.

#### Linked reordered two-head admission

At frozen `4669a374d84e99bffc20d231588789200db6951d`, the standalone
`0x09` parser accepted the delayed order `3–33, 46, 47, 34–45, 48–138`
in all six phase/head cases. The logical peak charges borrowed K/V,
the other head's Q43 query or the prior Q20 projection, and the
pre-drop result: 412 and 389 towers against 430. The original and
partial orders, bad dependencies, duplicated SSA, layout and coowner
drift, and stale admission echoes refused. The existing `0x08` gate
and live selectors were unchanged.

The single supervised arm64 C++17 link used the two-TU command above
with `PLLM_OPENFHE_Q54_REPLY_TEST` and pinned unreduced native64
OpenFHE 1.6.1. It exited 0 without warnings. The binary depended
dynamically only on libc++ and libSystem; its SHA-256 was
`a1ef1f35bd7c2fa99832a8579ef89a21fa902711cc36911353e7302f940fced3`.
The single supervised invocation was:

```sh
/usr/bin/timeout -k 10 600 "$run/q54-parser" check_generated_q54_reordered_value_parser \
  "$run/inputs/provider.plan" "$run/inputs/client.fixture"
```

The parser exited 0 with exactly `PASS check_generated_q54_reordered_value_parser`,
LF and EOF. Evaluation-key registries stayed empty. Both process groups
retired, both supervisors finished without cleanup errors, scratch was
empty, and the source, executable and mode-`0400` full-arm input pins
matched after execution.

| Local supervised operation | Peak sampled aggregate RSS (B) | Minimum sampled availability (B) |
| --- | ---: | ---: |
| C++17 link | 532,103,168 | 13,451,198,464 |
| Reordered-value parser | 700,923,904 | 13,406,044,160 |

The same launch, availability, RSS and disk floors applied. Build
scratch started with 18,334,257,152 B free; pressure stayed normal and
swap use and Mach swapouts did not grow. These are parser measurements
and logical tower counts. Encrypted arithmetic and its physical
overlap remain unverified.

#### Dormant reordered arithmetic

`GeneratedQ54Evaluator` constructs `Q54DelayedValueAttention` privately
from the generated phase's canonical attention plan. It checks the public
parameters and admits both heads before either runs. The `0x09` parser
still checks value-only admission without keys. The modeled path reaches
the checked residual in source only: both mode 8 ABI entry points refuse
before I/O, and the evaluator refuses before the tail or reply. The
value-only schedule does not implement the modeled score and reciprocal
windows.

`ContinuationKeys` now carries weak address/control-block witnesses for
relinearization and +4 (index 625), recorded only after the spool verifies
the epoch and record digest for that key ID and before registry insertion. The
private precondition checks the current phase, registry owner, both
spool-loaded keys and their sole strong owners. Stage entry invalidates
the previous witness phase before any check or replacement can throw,
and marks the new Attention phase only after replacement succeeds.
Retirement clears the recorded identities after the keys expire. This
precondition runs at the repack handoff, before each head and at finish.

`evaluate_prefix` binds the verified Source and session to the phase.
After repack and Attention key entry, `HeadPair` records weak witnesses
for both queries and resident score K/V. Each head burns its claim
before checking ownership and advances only after projection succeeds.
Head 0 checks the sibling query; head 1 checks the projection produced
by head 0. After both heads finish, the modeled path retires live K/V
before reading Skip. Only sealed raw K44/V25 can cross phases; the
K43/V24 attention copies are rounded once per accumulated prefix. The
returned residual is checked at Q20 and bound to the Source and Skip
digests. This source path does not establish live ciphertext accuracy
or completion of the 15-stage key retirement barrier.

At SSA 126 the shared evaluator uses ordinary relinearizing
`EvalMult` on Q27/Q24 inputs. Q24 stays at degree 2 and scale
`A24²` through seven `EvalRotate(+4)` calls and three `EvalAdd`
calls. It checks both add operands, each physical rotation result,
and the final two-component raw result. Raw SSA 133 is allocated
before either add input retires. Only then does it drop the last
limb with `ModReduceInternalInPlace(…, 1)`, check the Q23 basis and
degree 1, exact pre-reset `A24²/q23`, and relative drift to `A23`
before setting the nominal scale and rejoining SSA 134–138.

The 412/389-tower quote represents 824/778 MiB of two-component
payload. It counts resident K/V once, the distinct sibling, and
raw-result allocation before retirement.
During the raw add, two distinct Q24 operands and a new Q24 result
can coexist (144 MiB of coefficient payload); a reference alias is
not a second payload. During chained rotations, the original input,
preceding intermediate, and next result may also coexist. At
`N=131072` each native64 limb is 1 MiB: an extra Q24 pair is
48 MiB and a Q24P20 digit, extended pair, and down pair are
44/88/48 MiB. The prior 308 MiB rotation and 390 MiB product
estimates apply to the Q24 interval. The full attention estimate
peaks at 410 MiB of scratch against 416 MiB at Q42 SSA 15/22;
product scratch peaks at 397 MiB at SSA 3. For the Q27/Q24
multiply, input alignment can copy both operands (102 MiB), and
multiplication can produce three Q24 polynomials (72 MiB) before
relinearization. The combined 7,907,067,180 B host estimate remains
conditional on NTT caches and retirement of owners and temporaries.
The 3,159,039,018 B disk estimate against 3,221,225,472 B excludes
capture storage. These are source estimates, not measurements or
admission to an encrypted run.

A separately scoped allocator and owner census needs timestamps and
allocation lifetimes inside OpenFHE's multiply and HYBRID rotate
calls at SSA 3, 15, 22, 126 and each physical switch at 127/129/130/132.
At the shared evaluator boundary, count live ciphertext identities
with the resident K/V and sibling, immediately after raw SSA 133
allocation, after its drop, and after last-use retirement. These
observations must cover the allocator peaks inside the calls, which
cannot be inferred from the evaluator's input and output alone.

For separate stream parity, the exact seam is between the raw
state check and `ModReduceInternalInPlace` at SSA 133, and again
after the drop but before nominal scale reset. An independent
centered-drop oracle should compare both components and every
retained limb in coefficient order: subtract the centered residue
of the removed limb and multiply by the inverse of its modulus in
each retained limb. The measurement and parity protocols need their
own resource and custody review; this slice adds no instrumentation,
shadow ciphertext or capture path. Any live integration still owes
the existing 15-stage key retirement and finish barrier.

#### Standalone nonzero public centered-drop oracle

`check_generated_q54_public_centered_drop` takes only the pinned
generated full-arm provider plan. It verifies exact EOF and releases
the decoded plan before allocating the operand. It uses phase 0's
checked raw/drop/rejoin trace and the ordered Q24/Q23 prefix of the
pinned public Q/P basis. Selectors `0x08` and `0x09` keep their existing
controls.

Two public synthetic components each have 16 spaced nonzero input
coefficients, including signed half-neighbors and wraps at retained
moduli. The fixture encodes them in the full ring and does one actual
OpenFHE drop. Before nominal scale reset, it inverse-transforms one
retained limb at a time and compares all 6,029,312 canonical words in
component, limb and coefficient order, in 512-word slices. The
reference rounds the original signed integers before RNS encoding;
it does not use OpenFHE's inverse-modulus factors. A mismatch even on
the last word prevents `PASS`. There is no external coefficient stream
or capture.

The source-based incremental coefficient-buffer charge is 49 MiB
against the 64 MiB estimate: 48 MiB for the Q24 operand, plus at most
one serial 1 MiB modulus-switch temporary (the removed limb is moved
out, not copied). After the drop, the 46 MiB operand and single
1 MiB comparison copy coexist. The in-place transforms reuse the
context's precomputed NTT tables; the sparse literals use 256 B.
This counts buffers, not measured aggregate RSS or allocator overhead.
The existing launch floor and runtime caps still apply.

CPU checks reran the sparse transform prototype (94,208 words and 20
refusal controls) and compared the new full-ring coefficient model
against centered-residue reduction across all 6,029,312 words. A
mutation of the final word refused. This does not establish linked
OpenFHE behavior.

For a separately authorized native check, use the same pinned arm64
C++17 two-TU link above with `PLLM_OPENFHE_Q54_REPLY_TEST` on both
sources. Supervise the following invocation using the existing
resource policy and the sole provider fixture pin above:

```sh
/usr/bin/timeout -k 10 600 "$run/q54-parser" check_generated_q54_public_centered_drop \
  "$run/inputs/provider.plan"
```

Require exactly `PASS check_generated_q54_public_centered_drop`, LF
and EOF, with empty evaluation-key registries and confirmed retirement.
This is a public arithmetic fixture with no rotations or live roles.

The single supervised link and check both exited 0 at clean detached
`c8ce644daed877e32012862264c5a769af310f66`. The link used the exact
`/usr/bin/timeout -k 10 600 /usr/bin/xcrun clang++` command above,
with the pinned serial unreduced native64 OpenFHE 1.6.1 installation
(upstream `b59e1f291965f14fbee5172cd83a20f5b856204f`). It emitted no
warnings. The arm64 binary linked dynamically only to libc++ and
libSystem; its SHA-256 was
`646fbcc808072fb8add53e0963aa3b04d62cba9a3a9386e2b0f6368130023d95`.

The invocation above emitted exactly `PASS check_generated_q54_public_centered_drop`,
LF, then EOF. This verifies all 6,029,312 ordered coefficient
comparisons and the pre-reset metadata on the actual public drop.
The evaluation-key registries and scratch were empty. Both process
groups retired without monitor cleanup errors, and the frozen
source, executable and the mode-`0400`, 107,584,483 B provider plan
pins matched afterward. The provider SHA-256 was
`836067fefa4c713233e7346f6355bb7aaaa4cdd083cf85dcbb0fb8cef1c51cdd`.

| Local supervised operation | Peak sampled aggregate RSS (B) | Minimum sampled availability (B) |
| --- | ---: | ---: |
| C++17 link | 533,692,416 | 13,432,176,640 |
| Public centered-drop parser | 757,006,336 | 13,459,046,400 |

Both passed the unchanged 9,219,061,234 B launch floor, 1 GiB ongoing
floor, 8 GiB sampled RSS cap and 3 GiB disk floor, with 100 ms
sampling. Link scratch started with 17,813,893,120 B free. Pressure
remained normal; measured swap-use and Mach swapout growth were zero.
Encrypted rotation, live key-switch error and physical overlap in the
generated evaluator remain unverified.

### Generated selector-1 head ownership positive control

Clean detached `ba85b759b1bc2c55d2cfe8047dbeb8e843a976bf` passed the
standard serial Release CMake 3.31.10 build with the pinned static,
native64 OpenFHE 1.6.1 install at upstream
`b59e1f291965f14fbee5172cd83a20f5b856204f` and the serial locked offline
Rust/Cargo 1.85.1 Release build. Each build stage used a 600 s timeout.
Probe SHA-256:
`e2e56906e0633a527173475e2f81ea7dfb97fbcca945b271cd52bd0276391374`.
The exact mode-`0400` provider plan and client fixture SHA-256 pins were
`836067fefa4c713233e7346f6355bb7aaaa4cdd083cf85dcbb0fb8cef1c51cdd`
and `98b0a0c200a8301320b6ac490215ce45548935d1f546d494f997a92df9038745`.

One local `--generated-q54-probe` request used those inputs, private
scratch, the existing resource supervisor, and `--timeout 2700`.
The launcher exited zero with empty stderr. Both roles exited zero,
the committed reply and strict EOF were accepted, and process groups
and monitor retired cleanly. Scratch was empty and detached source,
executable, and input pins matched after the run. The client accepted
all six committed terminal outputs and the independent audit checked
all 24,576 slots. Since publication requires the head-pair checks before
each phase's K/V retirement, this establishes the native ownership
happy path for both heads at all three phases, through the 15-stage finish.

**Numeric verdict: miss (`numeric_pass: false`).** All six active RMS
rows exceeded `1e-7`; RMS padding missed at prefix 4 only. All MLP
and MLP padding checks passed.

| Prefix | Worst active RMS relative L2 | RMS padding max | MLP padding max | All-slot MLP max error |
| --- | ---: | ---: | ---: | ---: |
| 4 | 1.38608e-7 | 1.70382e-7 | 9.15984e-8 | 3.27450e-7 |
| 5 | 1.33475e-7 | 9.77530e-8 | 7.91028e-8 | 2.86602e-7 |
| 6 | 1.29570e-7 | 8.31821e-8 | 8.00002e-8 | 2.39499e-7 |

Preparation took 0.409 s; work and assessment took 1,471.261 s.
Peak sampled aggregate RSS was 5,513,969,664 B against the 8 GiB cap;
minimum sampled availability was 10,432,659,456 B. Pressure ended
normal, both swap growth counters were zero, and the supervisor
reported no resource failures or cleanup errors. Ordinary aggregate
output: `target/q54-headpair.XHo5iWtm/selector1-report.json`.
No second draw ran. This control does not qualify numeric accuracy,
linked refusal behavior, delayed arithmetic, or trained execution.

### Linked no-key SSA3 public drop

At clean, frozen `0a0e6a9cfc8b3438f049f55d17a44311d20229bb`, the
single arm64 link above used serial unreduced native64 static OpenFHE
1.6.1 (`b59e1f291965f14fbee5172cd83a20f5b856204f`). The binary used
only libc++ and libSystem dynamically; SHA-256:
`e64e35df06e152f48089d89d66dec6904a7e9f6aae6ee71ad26e039f34c9fcfe`.
The single invocation was:

```sh
/usr/bin/timeout -k 10 600 "$run/q54-parser" check_generated_q54_ssa3_public_drop "$PWD/target/q54-parity.tbyPbP9N/inputs/provider.plan"
```

Both exited zero with empty stderr. The fixture emitted exactly
`PASS check_generated_q54_ssa3_public_drop` + LF + EOF. It checked
84 ordered retained buffer addresses at the drop endpoints, all
11,010,048 coefficient words, pre-reset metadata and refusal controls.
Evaluation-key registries were empty. The mode-`0400`, 107,584,483 B
plan retained SHA-256
`836067fefa4c713233e7346f6355bb7aaaa4cdd083cf85dcbb0fb8cef1c51cdd`.

| Local supervised operation | Elapsed (s) | Peak sampled aggregate RSS (B) | Minimum sampled availability (B) | Free scratch disk at entry (B) |
| --- | ---: | ---: | ---: | ---: |
| Link | 5.53 | 608,747,520 | 13,316,833,280 | 20,996,050,944 |
| SSA3 public drop | 2.06 | 855,392,256 | 13,283,803,136 | 20,915,298,304 |

Both passed the 9,219,061,234 B launch floor, 1 GiB ongoing floor,
8 GiB sampled RSS cap and 3 GiB disk floor at 100 ms sampling. Pressure
stayed normal and swap-use and Mach swapout growth were zero. Both
groups retired and both monitors joined cleanly; scratch was empty
and source, install, plan and binary pins held. Endpoint address
matches do not establish continuous buffer lifetime or whole native
allocation fit.

### Linked no-key directed odd-root checker

At frozen `35129280fc8a8a1190349b63092c8c477065a244`, the single
arm64 link above used serial unreduced native64 static OpenFHE 1.6.1
(`b59e1f291965f14fbee5172cd83a20f5b856204f`). The executable linked
dynamically only to libc++ and libSystem; SHA-256:
`2bfcc4aa7c2837c5410cfe9cd9eb7b2f88fdfeb79b37825f44f808a33a0d477d`.

```sh
/usr/bin/timeout -k 10 600 "$run/q54-parser" check_generated_q54_odd_root_bound
```

Both commands exited zero with empty stderr. The sole parser invocation
took no fixture arguments and emitted exactly
`PASS check_generated_q54_odd_root_bound` followed by LF and EOF.
The no-key check exercised known-answer enclosures, cutoff and refusal
controls, and full-degree public-limb cases through OpenFHE's
coefficient-to-evaluation conversion.

| Local supervised operation | Elapsed (s) | Peak sampled aggregate RSS (B) | Minimum sampled availability (B) | Free scratch disk at entry (B) |
| --- | ---: | ---: | ---: | ---: |
| Link | 5.174 | 551,288,832 | 13,431,635,968 | 20,842,381,312 |
| Directed odd-root checker | 1.477 | 387,825,664 | 13,695,320,064 | 20,835,397,632 |

Both passed the 9,219,061,234 B launch floor, 1 GiB ongoing floor,
8 GiB sampled RSS cap and 3 GiB disk floor at 100 ms sampling. Pressure
stayed normal; swap use and Mach swapouts did not grow. Both process
groups retired and both monitors joined cleanly. Scratch stayed empty
at the preflight and postflight checks, and the frozen source, install
and executable pins held. Reports: `target/q54-odd-root.7wOQDeQt/`.
Aggregate RSS sampling did not isolate checker-specific scratch or
establish its allocation peak. Live evaluator linkage remains unverified.

### Linked no-key SSA15 split-rotation parity

At frozen `315480b0dcf36b71a7492e09e6147b0d9abce51f`, the single arm64
link above used serial unreduced native64 static OpenFHE 1.6.1
(`b59e1f291965f14fbee5172cd83a20f5b856204f`). The executable used only
libc++ and libSystem dynamically; SHA-256:
`b986f9ecbacf748ad2118a2983b0bbb3a041eba1029cefa8a3aeabe11a5e2fce`.

```sh
/usr/bin/timeout -k 10 600 "$run/q54-parser" check_generated_q54_ssa15_rotation "$PWD/target/q54-parity.tbyPbP9N/inputs/provider.plan"
```

Both commands exited zero with empty stderr. The sole parser invocation
emitted exactly `PASS check_generated_q54_ssa15_rotation` followed by
LF and EOF. Both `+512` steps at Q42 and counterfactual Q43 matched
the stock oracle on all 44,564,480 compared words and metadata.
Ownership and refusal controls passed; key registries stayed empty
with public synthetic inputs and no actual key generation, encrypted
execution or model input. The mode-`0400`, 107,584,483 B plan retained
SHA-256 `836067fefa4c713233e7346f6355bb7aaaa4cdd083cf85dcbb0fb8cef1c51cdd`.

| Local supervised operation | Elapsed (s) | Peak sampled aggregate RSS (B) | Minimum sampled availability (B) | Free scratch disk at entry (B) |
| --- | ---: | ---: | ---: | ---: |
| Link | 5.925 | 610,615,296 | 14,186,201,088 | 20,765,229,056 |
| SSA15 split-rotation parity | 6.982 | 1,838,284,800 | 13,318,078,464 | 20,759,396,352 |

Both passed the 9,219,061,234 B launch floor, 1 GiB ongoing floor,
8 GiB sampled RSS cap and 3 GiB disk floor at 100 ms sampling.
Pressure stayed normal and swap-use and Mach swapout growth were zero.
Both process groups retired, both monitors joined cleanly, scratch was
empty, and source, install, plan and binary pins held. Reports:
`target/q54-ssa15.6NjQkmUm/`. Sampled aggregate RSS includes the stock
oracle; internal allocation lifetimes and fit within 416 MiB of rotation
scratch remain unmeasured.

### Linked no-key SSA15 allocation check

One supervised parser invocation reused the original arm64 link; no
relink. At frozen `ffe72fa673f9211196a50c64d4254e530675642e`, native and
supervisor inputs matched `35aeb0edb7a459a9dd32466932fa0403a7590b0e`.
The link used serial unreduced native64 static OpenFHE 1.6.1
(`b59e1f291965f14fbee5172cd83a20f5b856204f`) with only libc++ and
libSystem dynamic dependencies. All 40 allocator replacement symbols
were strong external text symbols, including typed variants, with no
undefined or imported C++ allocator variants. Executable SHA-256:
`dfa5a99cb8393336470e053ca1c32312a0ce62aaae16994a3c08f98c048efd4a`.

`check_generated_q54_ssa15_allocations` exited zero with empty stderr
and the expected binding, Q42/Q43 step records, and final `PASS` line.
It consumed the mode-`0400`, 107,584,483 B public synthetic provider plan
to exact EOF and bound SSA15 to two `+512` rotations at index `63489`.
Plan SHA-256: `836067fefa4c713233e7346f6355bb7aaaa4cdd083cf85dcbb0fb8cef1c51cdd`.
Stock-oracle parity covered 44,564,480 words across both steps and
levels, plus metadata. Ownership, alias/refusal, allocator coverage,
retirement and empty key-registry checks passed.

| Q limbs | Step | Split peak (B) | Stock peak (B) | Limb births per arm |
| ---: | ---: | ---: | ---: | ---: |
| 42 | 1 | 287,884,316 | 417,918,924 | 788 |
| 42 | 2 | 375,977,116 | 506,010,652 | 788 |
| 43 (counterfactual) | 1 | 293,127,516 | 425,259,372 | 802 |
| 43 (counterfactual) | 2 | 383,317,644 | 515,448,428 | 802 |

Split peaked at `down0` in all four steps; split `down0` and stock
passed their respective floors. Per-arm peaks equaled step 2 peaks.
Both split arms fit the 436,207,616 B cap; stock exceeded it on step 2
only. These are observed live C++ allocation bytes plus 3,164,892 B of
fixed reservations; direct C allocations, mmap and dynamic-library
private storage are excluded. This check does not qualify the full
schedule or live evaluator.

Local elapsed time was 6.073 s; 100 ms sampled aggregate RSS peaked at
1,796,620,288 B, including the stock oracle, and minimum sampled
availability was 13,336,657,920 B. Scratch disk had 20,663,238,656 B
free before and 20,645,453,824 B after. Launch (9,219,061,234 B),
ongoing (1 GiB), RSS (8 GiB) and disk (3 GiB) limits passed with normal
pressure and zero swap-use or Mach swapout growth. The group retired,
the monitor joined, scratch stayed empty and source/install/input pins
held. Evidence: `target/q54-ssa15-allocation-parser.F2NSH9Z2/`.

### Linked no-key RMS alignment parity

At frozen `a75e4a106044f38217afea9b28b3dfedb403b5d2`, native sources
matched reviewed `5910620ee3bc5af31dce644ef3f8f5a04a45bf27`. The single
supervised link above used serial unreduced native64 static OpenFHE
1.6.1 (`b59e1f291965f14fbee5172cd83a20f5b856204f`) and emitted no
warnings. The arm64 executable used only libc++ and libSystem
dynamically; SHA-256:
`7c54c7c9cfd84af2e19a2f3a6a7cbce1e02f66aa5205f111f2e0e62d18d07709`.

```sh
/usr/bin/timeout -k 10 600 "$run/q54-parser" check_generated_q54_rms_alignment "$PWD/target/q54-parity.tbyPbP9N/inputs/provider.plan"
```

Both commands exited zero with empty stderr. The sole parser invocation
emitted exactly `PASS check_generated_q54_rms_alignment` followed by LF
and EOF. It consumed the mode-`0400`, 107,584,483 B provider plan to exact
EOF; plan SHA-256:
`836067fefa4c713233e7346f6355bb7aaaa4cdd083cf85dcbb0fb8cef1c51cdd`.

The fixture bound eight alignment edges (SSA 39, 40, 44, 52, 60, 62,
66 and 71) in all three Norm phases. For each edge it checked all
131,072 coefficients of both synthetic components through stock
OpenFHE's first retained prime (`q0`), including centered remainder
recovery and agreement with the borrowed divisor limb. SSA 71 repeated
with six discarded limbs zeroed instead of poisoned. Key registries
stayed empty. This qualifies the `q0` coefficient check; parity across
all retained limbs, native memory fit and encrypted accuracy remain
unverified.

| Local supervised operation | Elapsed (s) | Peak sampled aggregate RSS (B) | Minimum sampled availability (B) | Free scratch disk at entry (B) |
| --- | ---: | ---: | ---: | ---: |
| Link | 9.242 | 565,739,520 | 13,441,236,992 | 20,372,340,736 |
| RMS alignment parser | 4.500 | 1,338,310,656 | 12,954,009,600 | 20,364,447,744 |

Both passed the 9,219,061,234 B launch floor, 1 GiB ongoing floor,
8 GiB sampled RSS cap and 3 GiB disk floor at 100 ms sampling. Pressure
stayed normal; swap-use and Mach swapout growth were zero. Both process
groups retired, both monitors joined without cleanup errors, scratch
was empty, and source, install, plan and binary pins held. Reports:
`target/q54-rms-alignment.1ieznfYK/`.

### Linked no-key RMS product allocation check

One arm64 link and one parser run at clean, frozen
`501763b2d47dc811b119dc90322389610daa9159`. The native tree
`2518114503421d55e05002e5c8ecb456991f1360` matched reviewed `fa373dfd`.
The SSA15 allocation link argv changed only its final output path
(`link.json` SHA-256
`2fd545b335e43f2e0fdc35b20999e9605ac9b8db3369dc166a816f5a449c345a`).
Xcode selection was `/Applications/Xcode.app/Contents/Developer` with
no overrides. The default toolchain's `usr/bin/clang++` was a literal
`clang` symlink to the same-directory 124,520,368 B executable; both
paths hashed to
`fc5e3cbba6ad54059295cad716aacb05ace8235f5f7a6031f1d8c15d24bd6d66`.
Both identities held across both commands.

The link used serial unreduced native64 static OpenFHE 1.6.1
(`b59e1f291965f14fbee5172cd83a20f5b856204f`; 355-file install manifest
SHA-256 `6a232cbce62cb947198c2b7ee1440e14f27302577bc7b46f8b2bdeb90eda6f9b`).
It emitted no warnings. The arm64 binary imported only libc++ and
libSystem and retained SHA-256
`140ebdde8dacd596572e91dd9bb1c7dae3ab95186a2afb9ffe3ca5bb0d53333f`.

```sh
/usr/bin/timeout -k 10 600 "$run/q54-parser-allocations" check_generated_q54_rms_allocations "$PWD/target/q54-parity.tbyPbP9N/inputs/provider.plan"
```

Both commands exited zero with empty stderr. The parser consumed the
mode-`0400`, 107,584,483 B public synthetic plan to exact EOF and bound
the two product sites in all three Norm phases. Plan SHA-256:
`836067fefa4c713233e7346f6355bb7aaaa4cdd083cf85dcbb0fb8cef1c51cdd`.
Output was three `partition=unmeasured` rows, the SSA56 lifetime row,
then `PASS check_generated_q54_rms_allocations` + LF + EOF.

| Site | Operator allocation peak (B) | Resident limbs (B) | Aggregate scratch charge (B) | 416 / 712 MiB flags | Limb births |
| --- | ---: | ---: | ---: | :---: | ---: |
| SSA7 stock EvalMult | 1,018,267,296 | 423,624,704 | 597,806,164 | 0 / 1 | 970 |
| SSA56 stock EvalMult | 2,086,876,160 | 1,539,309,568 | 550,730,164 | 0 / 1 | 895 |
| SSA56 stock drop | 1,643,283,504 | 1,539,309,568 | 107,137,508 | 1 / 1 | 96 |

SSA56 component tail births/deaths were `13743/18923` and
`13842/19130`. From 1,172 held limbs, publication at event `19585`
transferred 96 limbs with no allocation, reaching 1,268 live limbs
before SSA44 retired after `19586`, leaving 1,170 live limbs. Generation
coverage, retirements, refusal controls and empty key registries passed.

| Local supervised operation | Elapsed (s) | Peak sampled aggregate RSS (B) | Minimum sampled availability (B) | Free scratch disk before / after (B) |
| --- | ---: | ---: | ---: | ---: |
| Link | 5.838 | 586,711,040 | 14,580,760,576 | 20,387,069,952 / 20,381,675,520 |
| RMS allocation parser | 3.283 | 2,797,010,944 | 13,593,264,128 | 20,381,655,040 / 20,381,503,488 |

Separate supervisor scopes passed the 9,219,061,234 B launch floor,
1 GiB ongoing floor, 8 GiB sampled RSS cap and 3 GiB disk floor at
100 ms sampling. Pressure stayed normal; swap-use and Mach swapout
growth were zero. Both process groups retired and both monitors joined
without cleanup errors. Scratch was empty at each boundary and all
pins held. Reports: `target/q54-rms-allocations.nhvk3p9n/`.

Scratch charges are observed interposed C++ allocation peaks plus fixed
reservations, less resident limb bytes. Direct C allocations, mmap and
dynamic-library private storage are outside this accounting; sampled
RSS can miss inter-sample peaks. Fit flags describe aggregate observations
only. Partition fit, full-schedule allocation fit, live evaluator
execution and encrypted accuracy remain unverified.

### Frozen Q54 odd-root and RMS partition acceptance

At clean `86243ee888cfe331020bdfb96c8fa7688a246636` (native tree
`7e35bb38484877dd9332355f6eeb5400cd07db6e`), the prior odd-root link,
odd-root invocation and RMS link passed (`target/q54-linked-proof.cjihb1ge/`,
gates 1–3). The odd-root invocation took 1.335 s, sampled 381,206,528 B
peak aggregate RSS and emitted exactly `PASS check_generated_q54_odd_root_bound`
plus LF and EOF. Its `C=500` cutoff, dense fit, concentrated rejection and
boundary controls used synthetic public inputs.

The first RMS child passed, but its supervisor expected HYBRID to include
the 3,163,572 fixed bytes already charged to arithmetic. The group and slot
were released; no resource report was saved for that invocation. Corrected
accounting accepted the retained stdout offline before a single fresh
supervised invocation, reusing the accepted RMS link without rebuilding:

```sh
/usr/bin/timeout -k 10 600 "$exe" check_generated_q54_rms_allocations "$plan"
```

`exe` was the absolute path to `target/q54-linked-proof.cjihb1ge/q54-parser-allocations`
(arm64, libc++ and libSystem only; SHA-256 `4c0b97b26fb456976c2f9be2a963bacae71cc23b60f63f730bf08ce83c685b74`).
`plan` was the absolute path to the same mode-`0400`, 107,584,483 B provider
plan pinned above. Source, binary, plan, Xcode selection and compiler
identity, and the serial unreduced native64 OpenFHE 1.6.1 install held
before and after; compiler, install and plan hashes match those above.

The fresh exit was zero with empty stderr, `PASS check_generated_q54_rms_allocations`
plus LF and EOF, and byte-identical stdout (SHA-256
`71405ee361826773a567da07df3065b89500e37512cfbe16aac00ab2286349b6`).
The resource report was saved before fresh offline numeric acceptance.
The report and stdout are in `target/q54-rms-recheck.07hsqqs9/`. Elapsed
time was 2.907 s,
sampled peak aggregate RSS 2,798,141,440 B, minimum sampled availability
12,865,191,936 B and free scratch disk 20,354,650,112 / 20,354,678,784 B
before / after. Under `supervise_ckks_control`, the 9,219,061,234 B launch
floor, 1 GiB ongoing floor, 8 GiB sampled RSS cap and 3 GiB disk floor held
at 100 ms sampling. Pressure stayed normal, swap-use and Mach swapout
growth were zero, scratch stayed empty, the process group retired and the
monitor joined without cleanup errors. The exclusive slot was released.

| Site | Inferred arithmetic / HYBRID limbs (MiB) | Measured non-limb (B) | Arithmetic / HYBRID upper bounds (B) | Resident limbs (MiB) | Aggregate scratch charge (B) | 416 / 712 MiB flags | Births |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| SSA7 stock EvalMult | 365 / 222 | 100,000 | 385,993,812 / 232,883,872 | 404 | 597,806,164 | 0 / 1 | 970 |
| SSA56 stock EvalMult | 335 / 207 | 209,920 | 354,646,452 / 217,265,152 | 1,468 | 550,730,164 | 0 / 1 | 895 |
| SSA56 stock drop | 99 / 0 | 166,624 | 107,139,220 / 166,624 | 1,468 | 107,137,508 | 1 / 1 | 96 |

The independent 416 MiB arithmetic and 296 MiB HYBRID bounds add measured
non-limb overhead to their respective inferred limb peaks; only arithmetic
adds fixed bytes. Aggregate charge is the operator peak plus fixed bytes
less resident limb bytes. The independent bounds are never summed. SSA56
tails were born/died at `13746/18927` and `13845/19134`. Publication at
`19589` transferred 96 limbs onto 1,172 held limbs (1,268 live); SSA44
retired after `19590`, leaving 1,170 live.

These are inferred partitions of interposed allocation traces for three
no-key synthetic stock calls. They do not establish full-schedule fit,
live evaluator or encrypted inference parity, or `C=500` on actual lifts.

### Generated Mode 8 local encrypted comparison

One local, unshaped encrypted draw passed at `b3699a94`. The generated
seed-643 request uses four prefill rows and two single-row decodes. For
each prefix the evaluator returns the residual, RMS and MLP ciphertexts.
The client compares all six active residual rows against the independent
clear enclosure and checks 8,192 terminal slots per prefix. This measures
one generated request; it does not bound fresh-key variability, trained
inputs or WAN performance.

| Prefix | Positions | Largest residual L2 upper | Largest RMS relative L2 | MLP max absolute | Largest absolute padding (both terminals) |
| --- | --- | ---: | ---: | ---: | ---: |
| 4 | 0–3 | 7.741e-9 | 3.737e-8 | 2.059e-7 | 4.113e-8 |
| 5 | 4 | 9.373e-9 | 4.576e-8 | 1.828e-7 | 3.298e-8 |
| 6 | 5 | 8.465e-9 | 4.488e-8 | 2.045e-7 | 4.058e-8 |
| Required | all | < 0.001 | ≤ 1e-7 | ≤ 5e-5 | ≤ 1e-7 |

Maxima rounded up. `comparison_pass`, `residual_below_0_001` and each
phase's `numeric_pass` were true. Preparation took 1.082 s and role launch
through assessment took 1,350.200 s. The 100 ms monitor recorded peak
aggregate RSS of 5,452,349,440 B (8 GiB cap), minimum available memory of
11,711,889,408 B (1 GiB reserve) and zero growth in swap use and swapouts.
Both roles exited zero, scratch and stderr were empty, and retirement and
monitor join succeeded. The original `comparison.json` in
`target/openfhe-probe.vHaOCslA/` has a stale “live admission disabled”
label in `admission_estimate.scope`; `resource_policy` records the actual
supervised run. The 8,056,038,370 B admission estimate is not measured RSS.

#### Reproduce on Darwin arm64

Use the [serial probe build](README.md#build-the-serial-probe) with the
unreduced native64 OpenFHE 1.6.1 install. Add
`-DPLLM_OPENFHE_Q54_DELAYED_ATTENTION=ON` to CMake configuration and
`--features generated-q54-delayed-attention` to `cargo build`. Run from
the repository root with a fresh private `$run`, absolute `$probe` and
the [pinned generated provider plan](q54_custody_test.md#dormant-generated-continuation-plan).
To create just that plan, use the first Python command below; the supervisor
generates the client fixture in memory. With raw K44/V25 custody, launch
requires at least 9,384,099,344 B free plus inactive and 3 GiB free on the
scratch device. The extra V tower adds 2 MiB to the cache and 2.5 MiB to
the guarded peak (now 8,058,659,810 B). The encrypted results above predate
this change.

```sh
umask 077
mkdir "$run/scratch" "$run/tmp"
plan="$run/provider.plan"
PYTHONPATH="$PWD/python:$PWD" .venv/bin/python -Bs -c '
import sys
from examples.benchmarks.openfhe_fixed_upstream import generated_sealed_continuation
with open(sys.argv[1], "xb") as f:
    f.write(generated_sealed_continuation()[0])
' "$plan"
chmod 400 "$plan"
/usr/bin/env -i PATH=/usr/bin:/bin LC_ALL=C TMPDIR="$run/tmp" \
  PYTHONPATH="$PWD/python:$PWD" OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 "$PWD/.venv/bin/python" -Bs -c '
from pathlib import Path
import sys
from examples.benchmarks.openfhe_fixed_upstream import _run_generated_q54_delayed_comparison
print(_run_generated_q54_delayed_comparison(*map(Path, sys.argv[1:]), timeout=2700), end="")
' "$probe" "$plan" "$run/scratch" >"$run/comparison.json" 2>"$run/comparison.stderr"
```

Require clean supervision and `comparison_pass: true` in the staged JSON.
Finite numerical misses can still return a zero process status.

### Generated K4 PRE64 local comparison

One local, unshaped encrypted draw passed at `9e8d61c8` with the sealed
K4 PRE64 plan. The client checked six residual rows against the independent
clear enclosure and 8,192 RMS/MLP terminal slots per prefix. All three
phases passed, as did `residual_below_0_001` and `comparison_pass`.

| Prefix | Positions | Largest residual L2 upper | Largest RMS relative L2 | MLP max absolute | Largest absolute padding (both terminals) |
| --- | --- | ---: | ---: | ---: | ---: |
| 4 | 0–3 | 7.750e-9 | 3.389e-8 | 1.071e-7 | 5.019e-8 |
| 5 | 4 | 7.914e-9 | 3.461e-8 | 1.276e-7 | 4.901e-8 |
| 6 | 5 | 6.684e-9 | 3.360e-8 | 1.199e-7 | 5.566e-8 |
| Required | all | < 0.001 | ≤ 1e-7 | ≤ 5e-5 | ≤ 1e-7 |

Maxima rounded up. Preparation took 2.497 s and role launch through
assessment took 1,341.493 s. The 100 ms monitor sampled peak aggregate RSS
of 5,205,786,624 B (8 GiB cap), minimum available memory of 10,530,127,872 B
and zero growth in swap use or swapouts. Both roles exited zero, scratch
was empty and the supervisor reported no cleanup errors. The admission
estimate was 8,058,995,820 B. An earlier attempt stopped on host memory
pressure before assessment.

Four more sequential launches with the same serial probe and sealed plan
passed with fresh keys. All five completed draws checked six residuals and
24,576 terminal slots each, with zero growth in swap use or swapouts and
no reported cleanup failures. Reports: `target/k4-pre64.K2IvKolF/local.json`
and `local-2.json` through `local-5.json`.

| Draw | Role launch through assessment (s) | Sampled peak aggregate RSS (B) |
| ---: | ---: | ---: |
| 1 | 1,341.493 | 5,205,786,624 |
| 2 | 1,361.823 | 5,445,730,304 |
| 3 | 1,341.904 | 5,420,367,872 |
| 4 | 1,407.416 | 5,201,690,624 |
| 5 | 1,427.571 | 5,224,923,136 |

Across all five, the largest residual L2 upper bound was 1.044e-8, RMS
relative L2 was 5.756e-8, active MLP absolute error was 2.700e-7 and
absolute padding was 7.396e-8 (rounded up). This measures repeatability
on one generated input, not a failure-rate bound or trained accuracy.

Use the [local Mode 8 recipe](#reproduce-on-darwin-arm64) with these
substitutions for the generated 4/1/1 request:

1. Configure a fresh serial adapter with `-DPLLM_OPENFHE_Q54_K4_PRE64=ON`
   and build the probe with `--features generated-q54-k4-pre64`.
2. In the provider-plan command, import and call
   `generated_k4_sealed_continuation` instead of `generated_sealed_continuation`.
   Use element zero for the read-only plan. The supervisor regenerates the
   matching fixture and independent references in memory.
3. Pass `timeout=2700, k4=True` to `_run_generated_q54_delayed_comparison`.
   This profile requires local transport, 9,385,903,339 B free plus inactive
   at launch and 3 GiB free on the scratch device.

Check `comparison_pass`, the three phase results and `resource_policy` in
the staged report. The offline K4 quote's transport figures estimate the
Mode 8 wire shape; they are not measured K4 traffic.

#### Local K4 evaluator thread comparison

Use one [OpenMP build](README.md#run-probe-commands) for both arms. Configure
the adapter with `-DPLLM_OPENFHE_Q54_K4_PRE64=ON` and
`-DPLLM_OPENFHE_Q54_K4_OPENMP=ON`, leaving Mode 8 off. Build the probe with
`--features generated-q54-k4-openmp` and the matching `PLLM_OPENFHE_OPENMP_LIBRARY`.
Use the same read-only K4 plan and isolated environment above. Keep the
parent at `OMP_NUM_THREADS=1` and run the comparison twice, sequentially,
with `k4=True, evaluator_threads=1` and `k4=True, evaluator_threads=4`.
Save each report separately. Each invocation generates fresh keys.

The runner sets the evaluator's startup thread limit. Context setup, plan
validation and the client stay serial. After closing the plan, the evaluator
requires an OpenMP probe team of the requested size. This checks availability,
not sustained utilization. Both arms share the continuation scratch allowance,
resource policy and numerical thresholds. Compare `elapsed_seconds` (role
launch through assessment) and `resource_policy.sampled_peak_aggregate_rss_bytes`
only after both reports pass and `evaluator_threads` matches each request.

One local pair using the same OpenMP binary and generated K4 PRE64 plan
passed all six residual rows and 24,576 terminal slots in each arm. Both
reported zero swap growth, zero swapout growth and no cleanup errors.

| Evaluator threads | Launch through assessment (s) | Sampled peak aggregate RSS (B) |
| ---: | ---: | ---: |
| 1 | 1,306.364 | 5,458,788,352 |
| 4 | 721.958 | 5,499,715,584 |

Four threads reduced elapsed time by 44.7% (1.81× speedup) with 39.0 MiB
more sampled peak RSS. This is one fresh-key draw per arm, serial first,
on the generated input. It does not establish trained-checkpoint performance
or scaling beyond four threads.

### Generated Mode 8 simulated WAN

One encrypted draw at `a9b474ab` passed with the same generated 4/1/1
request and native probe as the local run. The pipe relay enforced shared
100 Mbps download and 40 Mbps upload per party with a 16 KiB burst and
no added latency. It counted each encrypted stream once, excluding the
local client fixture, provider plan and decoded result.

| Direction | Measured bytes |
| --- | ---: |
| Client → evaluator, including evaluation keys | 3,258,975,419 |
| Evaluator → client, including all nine reply frames | 201,327,070 |
| Total | 3,460,302,489 |

The upload and download ledgers each matched the total. From the fixed
wire layout, nine evaluation-key records of 296 MiB + 72 B each account
for 80.7% of all bytes. Preparation took 1.065 s. Role launch through
assessment took 2,184.826 s, including 2,184.772 s with the pacer active.
That interval includes computation; the local and paced draws do not
isolate transfer time.

| Prefix | Positions | Largest residual L2 upper | Largest RMS relative L2 | MLP max absolute | Largest absolute padding (both terminals) |
| --- | --- | ---: | ---: | ---: | ---: |
| 4 | 0–3 | 7.366e-9 | 3.643e-8 | 7.058e-8 | 4.802e-8 |
| 5 | 4 | 7.693e-9 | 3.149e-8 | 6.956e-8 | 4.012e-8 |
| 6 | 5 | 7.727e-9 | 3.463e-8 | 7.009e-8 | 3.614e-8 |

Maxima rounded up. All six residuals and all three terminal phases passed
the local numerical gates. The 100 ms monitor recorded 6,242,172,928 B
peak aggregate RSS (8 GiB cap), 11,530,338,304 B minimum available memory
(1 GiB reserve), and zero growth in swap use and swapouts. Both roles
exited zero, retirement and monitor join succeeded, and scratch and stderr
were empty. The report is `target/q54-wan.5XF8gkoh/comparison.json`.

To reproduce, use the [Darwin instructions](#reproduce-on-darwin-arm64)
with a fresh run directory and `timeout=2700, wan=True` in the comparison
call. The 5 MiB pipe allowance raises the launch requirement to
9,386,720,784 B free plus inactive with raw K44/V25 custody. In addition to the numerical and
resource checks, require `wan_emulation.enforced`, verified conservation
and the exact directional totals above.
