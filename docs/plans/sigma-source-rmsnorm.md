# Pinned public RMSNorm site: source reference

Candidate: `Qwen/Qwen2.5-0.5B-Instruct` at
`7ae557604adf67be50417f59c2c2f167def9a775`, `layer.1.input_norm`,
`model.layers.1.input_layernorm.weight`, shape `[896]`. This is the norm after
layer 0's MLP down projection and residual add, `layer.0.mlp_residual`. The
repository pins that revision and records a full checkpoint inventory digest in
`tests/test_checkpoint_pin.py`; that digest is not a pin for the individual
gamma tensor. The source-only comparison experiment
`benchmarks/research/sigma_source_rmsnorm.py` pins the config and the ordered
1,792 original BF16 gamma bytes separately. The local tensor bytes have SHA-256
`4e108f6b8790ef9cfcec937bad3e8d318c4f90b2ea82a842ddaa0fe72451791c`;
the local config matches the config hash in the repository inventory.

`rms_norm_source_reference.admit_rms_norm_source` lowers exact, locally
supplied config bytes through the ordinary semantic adapter and checks the
same weighted, zero-offset site in prefill and decode. The trusted caller's
reference pin binds source and revision, config hash, semantic site, exact
tensor key, shape, source dtype, SHA-256 of ordered source bytes, public custody
(dealer and both evaluators), quantizer and epsilon rounding. The Safetensors
reader checks the exact key and declared shape and dtype before reading and
preserves original float encodings, including BF16 signed zero. The resulting
coefficient bytes are signed little-endian i16 `floor(gamma * 4096)`. Private,
nonfinite, out-of-range, wrong-width and differently encoded weights refuse.
The reader verifies bytes against the supplied pin; it does not establish the
caller's trust, attest Hub provenance or authorize any runtime role.

The optional `NormHandoffPin` checks the expected residual producer in both
semantic phases before reading gamma. Its commitment binds the source pin,
producer ID, actual rounded energy and quantized gamma digest. It identifies
two distinct arithmetic schedules: FP32 RMS with BF16 casts before and after
gamma for the checkpoint reference, and signed Q12 floors before and after
gamma for the protected approximation. This is an independently pinned public
expectation. It does not authenticate a live producer or certify its range.

Tests use a distinct generated source ID, two layers of Qwen-shaped metadata,
and a single generated vector saved as Safetensors, with no checkpoint pin
pretended or inferred. For explicit epsilon `1e-6`, the exact conversion is
`896 * 2^24 * epsilon = 234881024/15625 = 15032.385536` sum-energy codes.
Nearest, ties-to-even gives `15032`. Missing, unrepresentable or nonpositive
rounded epsilon refuses; the semantic epsilon must also match the exact
parsed source decimal. Legacy native admission keeps `GUARD = 1`, a separate
paper-derived integer code. The generated-only native retained producer has a
distinct local pin for `15032`, bound to the generated source ID, norm site and
public projection. It does not import the Python source reference or select a
profile from transport bytes.

## Conditional numeric result

For signed Q12 codes `|x_i| <= 2^19`, put `S = sum(x_i^2)` and `E = S + 15032`.
This assumption is a numeric contract, not a claim about activations at the
pinned checkpoint site. All candidate energies are positive and below `2^50`.
With `e = floor(log2 E)`, `m = floor(128 E / 2^e)` and `D = m * 2^e`, the
existing inverse table returns `T = floor(sqrt(896 * 2^55 / D))`. Thus its
scale is Q12: the ideal unrounded inverse code is `I = sqrt(896 * 2^48 / E)`.
Across the full energy interval, `D <= 128 E < (129/128) D`, so
`-1 < T - I < I / 256`. Tests independently check all 8,192 adjacent-square
inequalities, the published table digest and all intersecting energy buckets.

The largest reachable `T` with the candidate guard is `4,103,703`, giving
`|x_i T| <= 2,151,522,238,464` and
`|floor(x_i T / 4096)| <= 525,273,984`. Multiplying by any admitted gamma code
gives a magnitude at most `17,212,177,907,712`, strictly below `2^48`; the
first product also stays below `2^48`. These are whole-range results
conditional on the input contract and candidate guard. The legacy native gamma
binding uses the whole-table maximum `502,196,753` and can admit only
`|gamma_code| <= 4378`. The guarded binding instead derives a conservative
inverse bound from `128 E < (129/128) D` and the producer's public guard.
Both dealer and evaluator require a match against the retained producer's
guard, source and semantic site before gamma material I/O. Its commitment
also binds the ordered codes and inverse table digest.

For an ideal real RMSNorm of the **same quantized inputs and gamma**, first-stage
normalized error from the table and floor is bounded by
`max(2^19 / 4096, 4096 * sqrt(896) / 256) + 1` Q12 codes, since
`|x_i| <= sqrt(E)`. Changing the rounded epsilon energy back to the exact
source epsilon contributes less than `4096 * sqrt(896) / (4 * 15031)` codes:
the energy perturbation is at most half a code, and the derivative is bounded
by `4096 * sqrt(896) / (2 * 15031)` throughout that interval. Gamma gain is at
most 8, and the final signed floor costs less than one code. Combined bound:
less than 3,857 output Q12 codes per coordinate, conditional on that contract.
Zero, signed near-epsilon and larger generated rows also match that envelope
against an independent high-precision mean-square RMSNorm formula. This bound
does not compare against original floating activations or checkpoint outputs.

## Local checkpoint comparison

The source-only experiment loads the pinned trained gamma and compares the two
cast orders on generated rows. Run from the repository root with
`python -m benchmarks.research.sigma_source_rmsnorm <snapshot>`.
The largest trained gamma magnitude is `3.25` (`13312` in Q12).

| Generated row | Different lanes out of 896 | Max absolute error (Q12 codes) |
| --- | ---: | ---: |
| Zero | 0 | 0 |
| Near epsilon | 639 | 32 |
| Signed | 770 | 112 |
| Endpoints | 0 | 0 |

These are deviations from the checkpoint-style BF16 arithmetic using generated
inputs. Separately, the generated native process fixture matched its independent
fixed-point oracle on all 896 lanes. That fixture used generated gamma and did
not exercise source-backed ingress.

## Consuming source-backed ingress

The managed source-backed route accepts two complete native Q24 projections,
ordered as projection and residual. The trusted request owner pins the
checkpoint handoff digest, norm site, both semantic edges, ordered projection
digests, epsilon energy and guarded gamma commitment. The owner and both
evaluators must agree on the source and one-use request binding before invoking
their producer drivers. Each predecessor uses its own tile contexts. The
handoff consumes both original rows, adds only masks on the dealer and only
masked words on each evaluator, and derives the sum wire from the two
predecessor nonces. It sends no clear residual and no separate residual addend.
Use only with the existing authenticated, honest-but-curious role adapters.

For each projection, the existing checked gate/up envelope and complete
coefficient row sums give a worst-case absolute Q24 bound. Admission adds the
two bounds and requires the sum to be strictly below the quarter ring and at
most `2^31`. This symmetric bound safely includes the negative signed-floor
endpoint and gives `|floor(x / 4096)| <= 2^19`. The source contract only accepts
the native producer shape it can prove. It does not accept packet-supplied
ranges, observed extrema or a public pin as a substitute for the opaque rows.

## Generated tiled qualification

Commit `754a35dc19f868e34049924c85c648125ae670cc` qualified the generated
ring50/Q24 O+skip producer through final protected gamma. It consumes the
original producer owners with exact `256/256/256/128` coverage. The dealer and
two evaluator roles use separate Unix endpoints and the same managed successors
as the original cross-process fixture. The new fixture moves owners into
role threads; it does not serialize or reissue them. It reduces masks and
masked words separately to ring40 after proving signed range. Only terminal
test-oracle output is reconstructed.

For `S = 4096` and signed Q12 context `c`, coefficient `o_i`, and skip `s_i`,
the independent signed `i128` oracle computes:

1. `r_i = c * o_i + S * s_i` in Q24; `x_i = floor(r_i / S)` once.
2. `E = 15032 + sum(x_i^2)` and table inverse `T` as specified above.
3. `n_i = floor(x_i * T / S)`, then `y_i = floor(n_i * gamma_i / S)`.

Both evaluators matched all 896 `y_i` exactly. Floors round toward negative
infinity. Collapsing the two final floors changes 292 lanes in this fixture.
Missing the second row receipt or replaying its receipt from another attempt
blocks entry to the interval stage. Missing the second gamma receipt blocks
terminal release. In all three cases neither evaluator nor dealer releases
output, the request rejects reuse, and all per-attempt charges retire.
This qualifies generated fixed-point composition only; the trained-gamma
BF16 deviations above are separate measurements.

Reproduce from that commit with Rust 1.85.1 and a disposable Cargo target:

```sh
mkdir -p target
export CARGO_TARGET_DIR="$(mktemp -d "$PWD/target/sigma-gamma.XXXXXX")"
export RUST_MIN_STACK=8388608
(
    set -e
    for filter in generated_tiled_q24_managed_through_gamma generated_width_896_ \
                  tiled_q24_ingress retained::owned::tests::; do
        cargo +1.85.1 test --locked --offline -j1 -p pllm-garble --lib "$filter" \
            -- --test-threads=1
    done
)
```

The four filters passed `1 + 2 + 3 + 5` tests, with zero failures or ignored
tests. Build and tests ran under a 600-second batch ceiling. Rust, config and
lock inputs matched before and after; the disposable target was removed.

## Remaining trained handoff

The optional producer pin checks both graphs before reading gamma. It binds
the MLP add's semantic order `[attention residual, down projection]`, the
attention add's ordered operands, the down input, weight key and shape, and
the Q12-by-Q12 dot/Q24 add/Q12 floor schedule. Native ingress names its
operands in `[projection, residual]` order. A runtime importer must make
that mapping explicitly.

The checked interval step multiplies each ordered coefficient by both input
endpoints, adds signed row minima and maxima in checked i128, applies any
declared dot floor, adds the Q24 residual, and checks the final signed Q12
floor and quarter-ring envelope. Existing native ingress uses that same
last check on intervals derived from complete native projections. The
standalone dot step yields public arithmetic only: caller-supplied intervals
cannot enter a material API or establish execution provenance.

The real residual is the earlier attention residual. It still needs an
authenticated role-local producer with a proven interval. The down projection
still needs independently pinned checkpoint coefficient bytes and proven
upstream ranges. A profile missing either must refuse. The source-backed
route is not connected to trained execution.

### Sufficient fixed-point certificate for layer 0

Use inclusive signed code intervals, checked `i128` arithmetic, and
`F([a,b]) = [floor(a/4096), floor(b/4096)]`. For a product interval use the
min and max of all four endpoint products. For a public coefficient use the
min and max of its two endpoint products. Check every operator's own
pre-floor signed ring envelope before rescaling; a small result after a
floor or later cancellation cannot certify an earlier ring operation.

- **Attention context:** for each query/head/channel, bound Q24
  `sum_{k in active keys} P_k * V_k` by the sum of product intervals from
  same-request Q12 probability and retained-V owners, in active-key order.
  Apply `F` once after summing. With only a uniform nonnegative `P_max`
  and symmetric `V_max`, `K * P_max * V_max` bounds the magnitude before
  the floor. Do not use exact unit softmax mass without a separate proof
  for the integer outputs. Concatenate the resulting context intervals in
  the approved full-head input order.
- **Attention residual:** for row `i`, compute the biasless Q24 interval
  `A_i = dot(O_i, C) + 4096 * Skip_i` from the Q12 context and original Q12
  skip. Do not floor the O dot before the add. The current generated
  producer holds `A_i` in ring50/Q24. A trained schedule must prove the
  exact protected scale/custody handoff that supplies both the MLP input and
  the final Q24 skip. If a schedule floors the attention row for the MLP
  branch, that branch has interval `F(A_i)`; it cannot stand in for the
  original Q24 skip. A Q12 skip lifted back to Q24 instead needs an
  explicitly approved cast contract.
- **Down projection:** bound each Q12 gated-product lane `G_j` by applying
  the qualified SiLU interval and the declared fixed-point product/cast
  schedule to the same-request gate and up intervals. For Q12 operands
  with a single Q24→Q12 product floor this is `F(SiLU_j * Up_j)`, after
  checking the Q24 product envelope. Any other native gate/up input
  scales need their exact operator-specific transfer and floor checks.
  Then compute `D_i = dot(Down_i, G)` in Q24 (zero dot shift, no bias).
  The final Q24 interval is `D_i + A_i`, mapped explicitly from semantic
  `[attention residual, down]` to native `[projection, residual]`.

A cheap sufficient test uses independently derived Q12 row absolute sums
`L_O[i] = sum_j |O_ij|`, `L_D[i] = sum_j |Down_ij|` and certified uniform
Q12 magnitudes `C_max`, `Skip_max`, `G_max`. For every output row require

```text
C_max * L_O[i] + 4096 * Skip_max + G_max * L_D[i] <= 2^31.
```

This implies the signed Q12 input bound `2^19`, includes the negative floor
endpoint, and fits the final ring40 quarter-ring envelope. It is a
sufficient symmetric test, not a claim that all broader intervals fail.
If loose, evaluate ordered signed coefficient/endpoints with the existing
checked dot/add/floor arithmetic; preserve native guards and check exact
signed endpoints. For tighter bounds, separate positive and negative
coefficient sums where interval classes share endpoints, or use the full
ordered coefficients for per-lane intervals.

**Concrete blocker:** `NormProducerPin` binds semantic edges and the down
shape/cast schedule. It cannot supply independently approved raw checkpoint
and ordered quantized bytes for biasless O/down, so there are no verified
signed row statistics. It also cannot supply full-head integer probability
and retained-V intervals, protected original skip bounds, or gate/SiLU/up
and product intervals bound to same-request owners. Generated ranges and
sampled activations cannot fill those gaps.

**Next gate:** extend the source-only pin/reference for both semantic phases
with exact O/down tensor keys, source dtype/shape/raw digests, and independently
approved ordered Q12 bytes/digests, layout, quantizer, accumulator/floor and
cast schedule. First exercise it with synthetic pins and certified endpoint
fixtures: reject changed bytes/layout, swapped operands, wrong cast, and
missing owner certificates; verify checked row statistics and near-limit
signed intervals against an independent integer oracle. A separately
authorized checkpoint read could then verify just O/down and derive those
statistics from pinned codes. The first trained material gate still needs
qualified protected producers to furnish the input certificates; reject
before issuance if any certificate is missing or any envelope fails.

### Ordered range reference

The generated Python reference verifies both matrices and retains the verified
O coefficient order. `ordered_q12_ranges` accepts complete ordered Q12 context
and skip intervals named by the selected phase, producer and projection
commitment. It computes the O interval from signed coefficient endpoints,
lifts each skip once to Q24, and applies the same separate ring and final floor
checks as the uniform reference. Down still uses the whole-unit native
gate/up envelope and verified down row sums. A generated corner-enumeration
oracle covers all 896 outputs, including a row where the ordered proof fits
and the uniform proof refuses.

These inputs are reference metadata. They do not authenticate a row, prove
lane order at runtime, or authorize tighter ranges in the native consumer.
The next trained handoff needs independently verified O/down pins, then
producer-issued ordered context/skip evidence bound to the actual phase,
request, row and one-use masks. The context proof must cover the trained
head/key layout and retained V; the down proof still needs protected gate/up
owners and exact casts. Native admission must refuse before material when
any link is missing or out of range.

### Generated post-norm source-row discriminator

`admit_rms_norm_source(..., gate_up=...)` can verify one complete output row
from each generated biasless gate/up matrix against independently supplied
raw and ordered floor-Q12 pins. Both semantic phases must connect the pinned
norm to the ordered gate/up edges and preserve the SiLU and multiply operand
order. The existing authenticated shard owner admits the exact BF16
`[4864,896]` metadata and reads only lane 0's 896 coefficients per branch.
The fixture observes three 1,792-byte logical reads after header admission
(gamma, gate, up); the shard seal and verified leaf reads are separate.

With BF16-representable generated gamma, the signed Q24 box bounds are
`[-804503136, 804504392]` and `[-2147156368, 2147154544]`. A one-code increase
in either designated coefficient exceeds its branch limit. The fixture
also refuses swapped branches, decode-only operand reorder, wrong layout,
changed raw bytes and wrong Q12 digest:

```sh
PYTHONPATH=python .venv/bin/python -m pytest -q tests/test_rms_norm_source_reference.py
```

These public bytes and conditional bounds give no authority over a native
owner. This discriminator does not consume the original Q24 residual or
attach a new successor to the mock `IMPORTED` barrier. The next protected
seam still needs a reviewed refreshed role-local import tied to both receipts,
and actual O/down ranges from the same request's producer owners.

### Candidate pin derivation and generated issuance gate

For a pinned local read, run from the repo root. The command authenticates the
config and single shard against the independently retained
[checkpoint lock](../evidence/orthogonal-frontier-qwen25-source-lock.json):

```sh
snapshot="$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775"
PYTHONPATH=python .venv/bin/python -m benchmarks.research.sigma_source_rmsnorm "$snapshot" --derive-projection-pins
```

The experiment checks the existing config and gamma pins first. It reads the
biasless `[896,896]` O and `[896,4864]` down matrices, independently quantizes
the original BF16 words with signed integer shifts, and hashes both the
original bytes and the ordered little-endian i16 Q12 codes. O uses output/input
order; down uses 256-input tiles, then output/input within each tile. Ordinary
source admission independently checks those digests and the ordered prefill
and decode graphs. The command emits candidate pins; approve them against the
existing checkpoint inventory before using them as independent expectations.

The reader resolves the exact local `model.safetensors` blob, seals the complete
988,097,824-byte file once, and parses bounded offsets from its authenticated
header. Both derivation and admission read verified leaves from that same
descriptor. Their logical tensor payload is 20,647,424 bytes (two O/down passes
and two gamma reads), plus config and Safetensors metadata; verification reads
whole covered leaves. Each pass quantizes 5,160,960 matrix coefficients.
Admission processes one matrix at a time; for down, each temporary float64
buffer is 33.25 MiB. These are logical read and allocation costs, not measured
disk traffic or peak process memory.

The generated native gate binds the checked coefficient digests, phase,
projection commitment, predecessor, down geometry and native gate/up bounds
to the retained request/row position and the five original O/skip mask
bindings. It reads the intervals from those owners, checks the Q24 lift and
dot, combines the result with the existing native down envelope, and verifies
the retained ring and signed Q12 floor before issuing any O+skip output mask.
The checked binding follows the O+skip owner into the retained energy stage.
The test checks correct energy and unchanged issuance counters on rejection.
Its one-channel context and gate/up bound are generated fixture contracts;
it does not issue or consume a down row.

The generated AttentionValues handoff can capture the original probability
and V dealer bindings before issuance. The pinned path consumes that
expectation and both original mask owners before entering the existing
contraction. A different V issuance for the same descriptor, consumer and
values is refused before any context mask is issued. Bilateral completion and
frame replay still use the existing coordinator. The protected O/skip gate
requires the opaque context owner from this pinned path, and refuses a newly
issued context for the same values before issuing any O masks. Its composed
fixture evaluates softmax, AttentionValues and O/skip through retained energy.

For one trained row, first verify the candidate pins in the checkpoint slot.
Then issue same-request, phase- and lane-bound intervals from the protected
probability/retained-V context producer, original skip owner and protected
gate/SiLU/up producers. Use the approved full-head O layout and the exact down
product/cast schedule, consume the actual original Q24 predecessors in native
`[down, attention residual]` order, and proceed through both RMSNorm floors and
gamma only after bilateral completion. Full-head context, the protected down
owner, and their trained range/custody qualification remain open.

### Private predecessor join validation

Validate the private join in a later generated-native slot, separately from
the frozen `cd41802d` packet. From the reviewed checkout, with Rust 1.85.1
and a fresh disposable `CARGO_TARGET_DIR`:

```sh
RUST_MIN_STACK=8388608 cargo +1.85.1 test --locked --offline -j1 \
  -p pllm-garble --lib \
  masked_wire_reference::public_projection::residual_floor::row_energy::retained::source_producer::tests::consumes_distinct_local_rows_and_adds_in_the_ring \
  -- --exact --test-threads=1
```

Expect one test: Q24 inputs `-1024` and `-2048` fit their declared bounds
and sum to `-3072`. The shared floor gives `-1`; flooring the inputs before
the join gives `-2`. The fixture also checks same-value reissuance, reversed
owners, an incomplete second row and wrong backing width.

The two producers do not expose a compatible bilateral handoff yet.
`ProjectionRow` can complete a native gated projection for one principal;
`SourceProducer` authenticates two native projection slots. Neither returns
a bilateral down owner tied to the exact protected gate/SiLU/up inputs,
phase and row, pinned down coefficients and product cast. The protected
O+skip fixture can consume the original producer after both evaluator
receipts, but `LocalTiledNormRequest` lowers that backing directly into its
first floor/energy attempt. It does not retain a separately scheduled
one-use Q24 branch for the second norm. Wiring must wait for those owner
contracts; a public pin, a native release packet or the first Q12 floor
cannot substitute for them.

### Owning the original O+skip row across the first norm

The current bridge has no scheduled retention operation. `Attempt::prepare`
in `retained/owned/tiled.rs` consumes `into_retained_q24` and obtains one
zeroizing Q24 backing per principal with its original storage lease. The
dealer's `prepare_backing` and each evaluator's `evaluate_backing` take a
`Release` by value. Underneath, `issue_tiles` and `evaluate_tiles` already
read borrowed slices, but `finish_energy` returns only the new Q12 floor
owners and energy. The Q24 owners are gone before both energy receipts are
accepted. `typed/internal_use.rs` has an ordered-use ledger and
`typed/gapars_terminal.rs` has a parent-owned borrow for its fixed D43
schedule. Neither authorizes a second use of this SIGMA residual.

Use a single private generated request owner for both norm sites:

1. Before O+skip issuance, have the protected range-gated path check a
   fixed two-use schedule: first floor/energy, then operand 1 (`O+skip`) of
   the `[down, O+skip]` join. Bind the schedule to the checked range
   commitment (including phase and the original context and skip bindings),
   the full first and second positions (plan, request, session, row,
   operation, consumer and use ordinal), and the expected down predecessor.
   Require the same request/session/row and the scheduled distinct consumer
   slots. Include the schedule in the generated attempt commitment; keep
   existing first-norm-only callers and their bindings unchanged.
2. After `into_retained_q24` succeeds and all three `Slot::accept` calls
   pass, bind the completed producer's nonce and backing binding to that
   schedule. Keep each `Release`, `Wire` and original lease under the same
   attempt. Factor the existing floor routines to borrow the local backing
   and take a fresh metadata-only floor `Wire`; `bind` mutates its binding,
   so it must not rewrite the retained Q24 identity. Keep the role-local
   backings and leases together throughout the scoped evaluator workers.
   The underlying tile protocols and completion exchange stay unchanged.
3. Keep the pending second slot private until `finish_energy` accepts both
   ordered receipts and both evaluator permits. The first-norm outputs can
   drive the next operations within the owning request; the pending Q24
   backing has no separate public handle. On second entry, take the pending
   slot before checking the exact completed down producer and all three
   scheduled roles and bindings. Only then move the originals into the
   private ordered sum. A mismatch burns the slot (`Context` on the first
   refusal, `Consumed` on reentry). Any error, cancellation or drop before
   the join destroys the request-owned Q24 backings before refunding their
   original leases. Do not accept raw `Release` or a public pin as authority
   for this entry.

The smallest checkpoint-free validation slice is the generated range-gated
fixture with a private, test-only consuming assertion at the second slot.
Use its second lane: `(-17 * -7) + (-2 * 4096) = -8073` Q24, which must
survive the first `-2` Q12 floor bit-for-bit. A test-only `-1` Q24 down term
gives `-8074` (floor `-2`) with the original, versus `-8193` (floor `-3`)
if the first floor was lifted back to Q24. Check the moved backing addresses
and each original lease across completion: 896 `u64` words (7,168 bytes)
per principal, no second Q24
allocation and no added openings or protocol frames. Reject same-value
reissuance and wrong request, phase, row, ordinal and role; assert no second
use after either success or refusal. Drop an evaluator completion with the
existing fault hook and cancel or drop after both receipts but before the
join; assert no second-slot entry and all three retained budgets back at
baseline. The test-only assertion must not accept a synthetic down owner
in a real entry point. A production-shaped join still needs the authenticated
completed down owner described above.

The generated-only slice keeps the first-norm result and all three original
backings in one private request. Its consuming test witness checks the
scheduled continuation against the completed producer nonce and binding.
The test compares both dealer packet reads and evaluator exchanges with the
first-norm-only path; the continuation itself runs no new protocol. The
original backings and their leases move together. On successful continuation
drop and dropped evaluator completion, the fixture samples each budget after
its Q24 backing has been zeroized and freed, immediately before and after the
row refunds. The original charge is 7,168 bytes per role; the dealer's attempt
charge remains live until those refunds finish.

Queued for a separate native slot at `29366f756214e05d43ff134707929f00eb8471bf`;
this exact selector is outside the frozen `cd41802d` packet:

```sh
RUST_MIN_STACK=8388608 cargo +1.85.1 test --locked --offline -j1 \
  -p pllm-garble --lib \
  masked_wire_reference::public_projection::residual_floor::row_energy::retained::owned::tiled::tests::generated_q24_retention_borrows_then_moves_original_owners \
  -- --exact --test-threads=1
```

The follow-up generated down join pins the two exact typed Q24 gate/up input
owners before O+skip issuance. Their ordered bindings cover source, plan,
session, producer, row, interval and issuance namespace. The native generated
producer consumes those owners, runs the existing floor-to-Q12, SiLU/up
product and Q12-weight down projection, and requires both role completions
before adding the down Q24 row to the original unfloored O+skip backing. The
test uses one gate/up lane and 896 outputs; changing producer, source, row,
issuance or coefficient order, or dropping the last valid peer frame, burns
the continuation. The expected lane is `-8074` Q24 (`-2` after floor);
flooring the residual early instead yields `-8193` (`-3`).

This is generated-only and local: gate/up inputs come from typed fixture
roots, the adapter uses the existing 40-bit native ring after checking the
typed input bounds, and the accounting is a fixture allocation estimate. It
does not establish an upstream trained gate/up producer, remote custody of
the down row, second-norm completion, or activation. Queue its own checkpoint-free
selector for native validation of this change, separately from both frozen
packets:

```sh
RUST_MIN_STACK=8388608 cargo +1.85.1 test --locked --offline -j1 \
  -p pllm-garble --lib \
  masked_wire_reference::public_projection::residual_floor::row_energy::retained::owned::tiled::tests::generated_typed_down_joins_original_q24_and_burns_on_refusal \
  -- --exact --test-threads=1
```

Completed down rows stay private to their overlap reservation. The consuming
join updates the rows in place and returns the same owner; diagnostics borrow
its rows. The ownership regression samples the ledger after all three backing
destructors and before the overlap refund, then checks the original baseline
after drop:

```sh
RUST_MIN_STACK=8388608 cargo +1.85.1 test --locked --offline -j1 \
  -p pllm-garble --lib \
  masked_wire_reference::public_projection::residual_floor::row_energy::retained::owned::tiled::tests::generated_typed_down_drops_backings_before_overlap_refund \
  -- --exact --test-threads=1
```

### Trained producer ownership map (static audit)

The pinned Qwen2.5-0.5B-Instruct revision above lowers through the dense
decoder graph in `crates/pllm-models/src/lib.rs`. In both prefill and decode,
layer 0 has these biasless output/input weight matrices:

| Operation | Checkpoint key / shape | Required protected owner at the handoff |
| --- | --- | --- |
| `layer.0.o_proj` | `model.layers.0.self_attn.o_proj.weight` `[896,896]` | Ordered Q12 `attention_hidden` from one completed context row and original Q12 `token_lookup` skip. Q12 dot plus one Q12→Q24 skip lift produces the original Q24 `attention_residual`. |
| `layer.0.gate_proj` | `model.layers.0.mlp.gate_proj.weight` `[4864,896]` | Same-request `layer.0.post_norm` Q12 input; signed Q24 full dot, 4864 lanes, consumed by `layer.0.silu`. |
| `layer.0.up_proj` | `model.layers.0.mlp.up_proj.weight` `[4864,896]` | Same `post_norm` row; separate signed Q24 full dot in the same lane order, paired with the gate in `layer.0.gated_multiply`. |
| `layer.0.down_proj` | `model.layers.0.mlp.down_proj.weight` `[896,4864]` | Completed Q12 SiLU/up product, after the existing native input and product floors; full Q24 down dot, with all 19 256-input tiles accumulated before joining the original Q24 residual. |

The context input follows `softmax` + `value_view` → `attention_values` →
`attention_hidden`: for the selected query, bind the ordered active keys to
the retained V cache and concatenate query-head/feature lanes in the semantic
reshape order. The generated `PinnedValuesMask` proves a bilateral completion
for its pinned probability and V owners; it does not vouch for the complete
trained layout or for the original `token_lookup` owner.

Reuse `SourceIdentity`, `EdgeDescriptor`, `ConsumerUse` and the native typed
binding for source/revision/implementation, selected semantic phase and
operation, exact wire/shape/numeric descriptor, row's first tensor index,
session, dealer namespace, issuance, and consumer. The retained `Position`
also binds request, row and use ordinal. The scheduled row must agree with the
descriptors for context, skip, `post_norm`, gate/up and down; each input must
come from its actual producer in the selected phase, with the complete lane
coverage checked before downstream material. The semantic final add orders
`[attention_residual, down_proj]`; the retained join orders `[down, residual]`
and floors after adding. The `layer.0.post_norm` branch needs its own bound
gamma and checked Q12 result; it cannot replace the original Q24 residual.
Before the gate/up ring50→ring40 handoff, check the signed Q24 bounds
`±(48 << 24)` and `±(128 << 24)` respectively. Floor each input to Q12, apply
the existing SIGMA SiLU profile, then floor the Q24 product once. Retain the
separate pre-floor ring checks for the down dot and the final residual sum.

**Missing dependency for the first new live gate:** a compiler/runtime owner
that consumes the bilaterally completed protected `layer.0.post_norm` row
and yields the exact two source-backed pre-floor gate/up owners under the
same request/row. The existing `remote_gated_block` takes client float32 gate
and up and returns client float32 product; its plan/session routing does not
preserve these integer projection owners. The separate compiler
`sigma_linear_activation` facade authenticates a bounded private slice, then
floors its dot and executes a different activation profile. Its pinned gate
fixture covers only 1×256 of `[4864,896]`; it cannot supply even one complete
896-input gate dot under its 256-element cap, a matching trained up owner,
or the pair of Q24 outputs this continuation requires. The O/down source
reader emits candidate matrix pins only. No approved full gate/up coefficient
pins or runtime bridge from source verification to these exact protected
owners were found.

The generated `rmsnorm_down::Pin::capture` verifies the supplied descriptors
against their actual owners, the dealer and row, and the declared Q24
envelopes; it does not derive the expected gate/up producer descriptors from
the admitted source graph. `Pin::evaluate` rejects substitutions before
`sigma_down::evaluate`, but uses one lane and local fixture roots. The next
checkpoint-free gate should compare two independently scheduled gate/up
descriptors against the producer-issued owners before any down material,
then test acceptance and matching-value wrong-source/row/producer refusals.
Without the paired producer owner, an extra generated root or a caller-pinned
digest would test a declaration without closing this dependency.

### First complete gate/up dot: row 0 in each matrix

Reuse the retained gamma stage and `pllm_core::streamed_matrix` resident
accumulator, conditional on approval of coefficients as public to the dealer
and both evaluators. Each principal can apply the same two ordered coefficient
rows to its own original gamma backing over the same ring. There are no
partial floors: `256/256/256/128` input tiles feed two scalar accumulators,
and reducing the low 50 bits once is exact. A coupled output owner must bind
the exact predecessor and both coefficient rows. Do not assume two linear
images of the same mask are independent new root masks; keep them in the same
custody and review any refresh and the ring40 SiLU/up material interface
before exposing a successor. If the weights must stay private from the
dealer, the local public MAC is inapplicable. Four bounded private matrix
contractions cannot be dropped into the D22 facade: it has neither gamma
ingress nor a checked pre-floor partial-sum owner.

On the dealer, `GammaDealer::accept` already spends the pending owner and
checks both `GAMMA` staged receipts. The evaluator's `PendingGamma` retains
its four output backings and predecessor leases, but can only wait for
retirement or use a test-only terminal oracle that copies its words. The
current `GAMMA` permit precedes the staged receipts. A paired projection
needs a new successor authorization after both receipts, on those same
private endpoints; it cannot treat the existing permit as completion.
Preflight the scheduled source, phase, `post_norm` site, request, row,
gamma issuance/wire, and both projection descriptors and ranges before
sending that authorization or issuing successor material. Move the pending
and accepted owners once, keep leases until their output backings die, and
withhold both outputs on mismatch, replay, or late peer loss. This requires
coordination on the retained gamma/control interface and the paired gate/up
material ingress; the frozen retained-Q24 continuation ends earlier at
energy and cannot supply this owner.

**Slice quote (prospective, not an admission or RSS measurement):** exactly
1792 coefficient lanes and 1792 MACs per principal. Two complete 896-input
rows mean 3584 source BF16 bytes and 3584 ordered signed-i16 Q12 bytes.
The dealer and two evaluators already hold 21,504 bytes of original gamma
word payload in aggregate; a continuation must borrow/move it without
copying. Budget 3584 packed coefficient bytes per principal if held
separately, one reusable 2048-byte decoded tile and two 8-byte accumulators
per principal: 16,944 incremental bytes for these buffers across all three.
This is below the 64 MiB limit for these buffers alone. A real admission
also needs exact wrapper, auth/read, control, cancellation, and any material/
refresh and overlap charges alongside the existing gamma/predecessor
reservations, with no refund-and-reacquire gap. One output lane per branch
does not cover the 4864-lane MLP or qualify down.

**Required source pins:** authenticate the locked config and exact local
shard first. Pin `layer.0.post_norm` (`model.layers.0.post_attention_layernorm.weight`,
original BF16 `[896]` bytes and ordered signed-i16 Q12 bytes), its epsilon
guard, and the protected affine output descriptor. For each gate/up tensor
in the table, bind the original biasless BF16 `[4864,896]` geometry and
output/input layout, exact row selection `[0,1)` × `[0,896)`, SHA-256 of
that row's original 1792 little-endian bytes and independently derived
1792 little-endian signed-i16 floor-Q12 bytes, and the two-phase
`post_norm`→projection graph/implementation identities. The published
1×256 gate digest cannot authenticate this row. Use the authenticated
descriptor plus verified range reads; do not load both full matrices.
With 64 KiB leaves, the three selected intervals are at most six covered
leaves per pass, in addition to header reads and the existing whole-shard
seal. Pins and certified gamma intervals must jointly prove the native
`±(48 << 24)` and `±(128 << 24)` limits before entering the ring40 consumer.

The generated Rust fixture
`generated_post_norm_gate_up_contracts_all_896_inputs_before_floor` uses
the shared accumulator on masked test words and expects exact signed Q24
`[-30688, -214816]`, whose Q12 floors are `[-8, -53]`. This fixture covers
dot arithmetic and tail lanes. It does not instantiate or authenticate
gamma owners or issue material. The actual continuation still needs
accepted-owner and wrong-owner/source/row/replay controls at the new
pre-authorization seam.

### Bilateral gamma → paired projection permit: proposed diff

Paths in this section are relative to
`crates/pllm-garble/src/masked_wire_reference/`. The first change ends at
an opaque, role-local pair permit: one complete 896-input dot per branch,
one Q24 output lane per branch. It needs no activation material.

| Owner and current callers | Proposed change and approval boundary |
| --- | --- |
| `public_projection/residual_floor/row_energy/retained/control/coordinate/truncation/index/inverse/normalization/gamma.rs`: `GammaSchedule`, `GammaDealer::accept`, `AcceptedGamma`, `PendingGamma`, `stage_gamma`. Callers: `normalization.rs::EvaluatorRequest::run_public_gamma`, `retained/owned/process/fixture/rmsnorm.rs`, and `retained/tests/process.rs`. | Retained-RMSNorm owner approves a private `gamma/gate_up.rs` child, consuming owner methods, and a new evaluator continuation entry in `normalization.rs` if the fixture needs it. Keep `run_public_gamma`, `retire`, `wait_for_retirement`, terminal oracles, and their existing transport transcript unchanged. Only the new path opts into pair control. |
| `retained/control.rs` (under the same row-energy directory): `ControlLink`, `Staging::{stage,accept}`, `frame`, and `receive`; shared by managed interval, product, truncation, index, inverse, normalization and gamma. | Use existing exact records and endpoints with separate pair tags. Retained-control owner approves the new phase and fixture transport; no new `ControlLink` method, shared framing edit, or new re-export is needed for an internal fixture. |
| `typed/rmsnorm_down.rs::{Pin,Inputs}` → `public_projection/sigma_down.rs::evaluate` → `masked_wire_reference.rs::{issue_reference_inner, MaskedInputs, Party::start, Party::advance}`. The generated caller is `retained/owned/tiled/retention.rs::ReadyRequest::join_down`. | Separate follow-up: SIGMA down and shared native SiLU/up material owners must approve a consuming role-local input adapter with reviewed refresh, delivery, burn and release semantics. Current adapter co-locates the dealer and both evaluator arrays; it cannot be the process-separated permit consumer. Leave the frozen caller and fixtures unchanged. |
| `typed/material.rs::{MatrixParty::export_material, MatrixImportPermit::import}` serves typed matrix packets; `typed/linear_activation.rs` and `pllm-compiler/src/sigma_linear_activation/execution.rs` build the bounded constructor from values. The active `typed/public_projection_residual*.rs` work is the Maverick typed projection path. | No edits to those paths for this permit. Existing matrix import consumes exact role-scoped material but cannot import a gamma mask/output or a paired SiLU/up permit. Changing typed material or using the active projection path would require its owner and coordinator approval. A trained runtime caller also needs the source-import owner to approve a row-slice capability and pins; generated fixtures can borrow fixed rows locally. |

**Contract sketch.** Keep `PairSchedule` and its constructor private to the
retained path. It accepts trusted local projection admission, not a peer
descriptor. Check ordered `[gate, up]` producer descriptors (distinct wires),
matrix row/extent/layout and both coefficient digests, signed scale and
interval proofs, and the authenticated gamma source, norm site and guard.
Bind phase/plan, request, session, row/first index, use ordinal, fresh gamma
issuance and wire, the actual gamma schedule binding, and the two output
descriptors to one domain-separated digest. Each principal must get its
expected gamma issuance, wire and commitment from local request admission,
not from a ready record or from the owner being checked. Require the
managed source on all three principals. Use the exact owner from the
gamma stage, never a public `capture` constructor or a reconstructed owner
from digest equality. Store or use the existing gamma schedule binding on
both sides; it binds the fresh gamma run through its predecessor chain.

```text
AcceptedGamma::authorize_pair(self, admitted_schedule)
    -> Result<DealerPairPermit, Error>
PendingGamma::authorize_pair(self, admitted_schedule)
    -> Result<EvaluatorPairPermit, Error>
```

Each method validates local inputs and reserves incremental capacity while
the original gamma owner is still charged. The dealer receives both
role-specific pair-ready records on the existing continuations, after
`GammaDealer::accept` has validated both gamma staged receipts. Each
evaluator sends ready only after local preflight and waits for the new
dealer permit; the gamma vote alone does not authorize the projection.
Use a separate pair `Staging` tag set and keep each evaluator's result
local. Pair `staged` acknowledges receipt of authorization and completed
local accumulation, so split `Staging::stage` at that point in the private
helper rather than sending staged before computing. Dealer returns its
permit only after both pair-staged receipts. Evaluator permits are private
to the endpoint and may only enter the next bilateral stage; this handshake
cannot atomically publish across two sockets. If a late frame fails, no
downstream stage starts, the coordinator closes both endpoints and any
local success retires there. Do not expose independent branches or raw
words to callers.

Each principal borrows its own original gamma tiles in place and computes
both dots with `accumulate_resident`; reduce to ring50 once after all 896
products. Move the gamma owner and lease into the new permit. Keep zeroizing
accumulators ahead of their incremental refund guard, and keep endpoints
tied to the owner on refusal/abort. No full-row copy, reimport, opening or
output-mask issuance is needed for the permit. One-use follows from moving
the private owners, with replayed old records refused by run-specific
digest and endpoint/role checks. Same-value reissues use a fresh gamma
issuance and cannot satisfy the previously admitted pair schedule.

**Charges and refusal seam.** Reserve both evaluators and dealer before
their ready/permit work, on top of still-live gamma and all ancestor
charges. Charge borrowed coefficient custody to its existing source owner
or charge the 3,584 packed bytes per principal once; quote the decoded
tile (2,048 bytes), two accumulators (16 bytes), actual simultaneous
wrapper/control buffers, endpoint lifetime, and any transport copies.
Under the proposed three-record handshake, pair control alone is six
41-byte records total (246 payload bytes across the two dealer links).
Check deadline/cancellation before and during MAC, erase partial outputs
on error, and check the existing caps before each principal sends ready.
Measure overlap and refund order in the generated fixture; the buffer
quote above is not a complete admission. The dealer must reject wrong
source, row/use ordinal, reissue, or swapped role before sending any pair
permit. On later errors, burn both pending branches and previously issued
gamma material; recover memory charges only after destruction and never
return issued material to inventory. A later SiLU/up
adapter must wait for both pair-staged receipts, prove ring40 bounds,
and reserve its whole material/transport overlap before first issuance.
Two linear images of one gamma mask are not independent roots.

**Proposed native filters, separate from the frozen selectors:**

- `generated_post_norm_pair_permit_binds_bilateral_owners`: extend the
  process fixture through genuine gamma owners, preserving the same
  backing identities and charges; assert both exact Q24 values from
  `generated_post_norm_gate_up_contracts_all_896_inputs_before_floor`.
  Count pair ready/permit/staged messages and zero new material calls.
- `generated_post_norm_pair_permit_refuses_before_issue`: fresh fixtures
  for wrong source, row or use ordinal, wrong role on an authenticated
  endpoint, same-value fresh issuance and recorded stale ready; assert
  zero pair-permit frames, zero successor material, and no replacement
  owner. Drop one gamma or pair-staged receipt as distinct cases: before
  gamma acceptance there is no pair permit, and after one pair permit
  arrives there is still no bilateral pair owner or successor issuance.
  Observe original destruction before refund on success and late failure.

**Generated terminal fixture boundary.** The two pair selectors above
exercise test-only control; no successor material or production publication
path is attached. `generated_post_norm_pair_permit_reserves_before_scan`
leaves 3,583 bytes free after gamma on each principal and requires resource
refusal before the first coefficient scan or pair record. The 3,584-byte
charge covers the borrowed static rows once per principal, including binding.

Loss of the second pair-STAGED receipt withholds both terminal markers and
both evaluator oracle files. A separate
`generated_post_norm_pair_permit_second_terminal_send_loss` fixture injects
failure before writing the second marker, after both receipts. The first
evaluator can write a temporary oracle containing two common masked words;
the second writes nothing and the dealer returns an error without masks.
Only the successful fixture branch combines words and masks, so no
reconstructed result is published by this harness on that fault. The
markers are sequential and provide no atomic cross-socket publication.
A future successor must keep endpoint results private and place any
externally visible success behind one publication owner that checks
bilateral completion.

**Generated native reproduction, 2026-12-11.** Frozen
`59fca2b5163fde5e96d34c89daa1401899d21952` (`sigma/6f89fc8c-test-type`)
is the direct child of `6f89fc8c` with only the test closure type annotation.
The staged command used Rust 1.85.1 and one 600-second bounded offline run:
`cargo test --locked --offline -j1 -p pllm-garble --lib generated_post_norm_pair_permit_ -- --test-threads=1`.
All four cases passed: `binds_bilateral_owners`, `refuses_before_issue`,
`reserves_before_scan`, and `second_terminal_send_loss` (4 passed, 1,209
filtered, 2.79 s; cold build 44.62 s). Ordinary output is retained locally at
`target/sigma-59fca2b5-native.log`.

Sampled process-tree RSS peaked at 1,817,559,040 bytes (1.693 GiB) during
build/link and 81,559,552 bytes (77.78 MiB) during fixtures. Available memory
was 9.7076 GiB at preflight, 9.3359 GiB before Cargo, and 8.9948 GiB at
the sampled minimum. Peak and final swap-used and Mach `Swapouts` deltas
were zero. Pressure was normal at preflight and cleanup; the fixture temp
was empty, and owned processes, the detached worktree, and Cargo scratch
retired before slot release. This run qualifies the generated terminal
fixture only.

**First unbound successor gate.** `gate_up.rs::pair_binding` checks admitted
gamma custody and hashes both supplied coefficient rows in order. Its
L1 check certifies ring50 fit, but neither authenticates those rows against
independently scheduled source pins nor certifies the narrower per-branch
SiLU/up envelopes. `pair_terminal_oracle` then returns two zeroizing words
per principal and retires the private `PairPermit`; it exports no
producer-issued, consuming pair owner. `rmsnorm_down::Pin::capture` pins
already-issued one-lane fixture roots against their supplied descriptors.
It cannot authenticate this predecessor; `Pin::evaluate` co-locates masks
and both evaluator inputs and is not a process-separated ingress.

The smallest useful next test is one generated pair with both 896-input
dots and an independently scheduled `[gate, up]` descriptor and coefficient
pin for lane 0. Derive the signed Q24 bound for each branch from the admitted
gamma interval and the exact ordered coefficients; enforce gate
`±(48 << 24)` and up `±(128 << 24)` before any ring40 material. Consume the
original per-principal pair owner once at that admission seam after both
staged receipts, without publishing words, minting roots, or treating the
two correlated linear images as independent masks. Keep the current terminal
fixture as a separate sink. Check acceptance with exact Q24
`[-30688, -214816]`; refuse swapped rows or descriptors, a ring50-valid but
out-of-envelope branch, same-value replacement issuance, wrong source or
row, and missing receipt or replay, with zero SiLU/up or down material
issued. This can stop at admission; any refresh or material delivery needs
its own reviewed role-local consumer. Trained execution still needs
authenticated BF16/Q12 source pins, full 4,864-lane bindings and envelopes,
and the trained Q24 residual/down join.

### Role-local ingress: contract gap

The current producer cannot hand off the charged pair after bilateral
terminal acknowledgment. The two `STAGED` receipts in `gate_up.rs` arrive
*before* terminal delivery. The dealer sends the markers sequentially and
never reads acknowledgments; each evaluator returns after its own marker.
`confirm` establishes peer agreement on masked words before staging, not
receipt of the markers. The second-terminal-send-loss fixture reaches
exactly this gap. Also, `pair_terminal_oracle` copies the two words out of
`PairPermit` and drops the original owner and lease before returning. That
test-only return cannot serve as an ingress token.

The ring40 implementation has reusable primitives: `issue_reference_inner`
accepts supplied masks, `transport::{export_party, import_party}` carries
one role's keys, and `Party::start` checks the native binding and nonce and
spends its phase. But transport import delegates monotonic admission to its
caller. Its binding covers the native plan/session/operation/index and
layout, not the predecessor pair issuance, coefficient pins, descriptors,
or bilateral receipts. The existing input path uses a separately owned
`MaskedInputs` vector; `sigma_down::evaluate` constructs both vectors and
drives both roles in one call. Neither path spends an authenticated original
pair or holds its charge through destruction.

There is a separate range-proof gap. For the existing generated rows, the
guard-derived absolute Q12 gamma bound times each row's L1 norm gives Q24
bounds of `22_097_803_476_992` and `65_215_468_797_952`. Both pass the
pair's ring50 guard but exceed `805_306_368` and `2_147_483_648`, the
native gate and up limits. These are conservative proof bounds, not
observations of the private dots. The oracle's small exact results cannot
substitute for a certified tighter envelope. A successor fixture needs
independently certified tighter gamma intervals or separately pinned
coefficient rows with provably small envelopes; the terminal coefficients
and expected results stay unchanged.

The minimum missing interface is a private consuming successor with a
role- and issuance-bound acknowledgment phase after terminal delivery.
The dealer may admit successor material only after both acknowledgments
for the same pinned pair. Evaluators keep the original pair and leases
until they receive matching admission on those same endpoints; one role's
receipt alone must not start ingress. The native side needs an in-owner
start path that borrows the original role-local words with ring reduction
at use, plus a one-use admission binding the exact keys to that pair and
role. Direct use of the projected masks as native input roots is rejected;
the refresh contract below is a separate dependency. A focused generated
regression should drop the second
acknowledgment after both markers arrive and observe zero native issuance
and backing destruction before refund on all principals. No existing
terminal or import API supplies that contract.

### Checkpoint-free numerical ingress certificate

`python -m benchmarks.research.sigma_gate_up_envelope` checks a separate
generated pair, each row covering `256/256/256/128` input lanes. The proof
keeps each coordinate's energy coupled to its inverse: `x_i² < E` by the
positive guard, and `128 E < (129/128) D` by bucket selection. Combining
these with the inverse formula bounds `(x_i T / 4096)²` strictly below
`896 × 4096² × 129/128`. The first signed floor therefore lies in
`[-123085, 123084]`. Multiply both endpoints by the exact signed gamma
code, floor by `4096`, and order the resulting endpoints. Summing the
signed minima and maxima of each Q12 coefficient product gives the exact
Q24 extrema of the enclosing box; the box corners are witnesses for
interval arithmetic and need not be realizable RMSNorm inputs.

| Generated lane-0 branch | Accepted Q24 interval | Limit | After increasing the magnitude of coefficient 1 by one Q12 code |
| --- | ---: | ---: | ---: |
| Gate | `[-804479904, 804481160]` | `805306368` | `[-805464576, 805465840]` |
| Up | `[-2147087600, 2147085856]` | `2147483648` | `[-2148072280, 2148070528]` |

The check also accepts both exact limit endpoints and rejects either
single-code overrun independently. Later admission must independently
derive and compare the scalar numeric binding
`3d2ca6bf2183a71e7e0ed93da576824153d2453dc0fbd11150722a5a6266186d`
alongside its existing source, gamma/table commitment, gamma issuance/wire,
request, row, ordered gate/up descriptors and role checks. The digest commits to the proof
domain, width, guard, exact gamma codes, lane intervals, ordered packed
coefficient digests, output intervals and limits. It is a numeric
certificate, not a custody token. Existing terminal coefficients, outputs
and tests are unchanged.

### Proposed private pair successor

Reuse `ControlLink` and the existing 41-byte `frame`/`receive` format.
Authentication comes from the original, role-pinned, request-owned endpoint;
the frame's role byte is checked against that endpoint, not used to establish
its identity. Endpoint drop closes it, and the adapter must honor the original
absolute deadline. The generated Unix streams exercise ordering and faults;
they do not qualify a provider transport. The evaluator peer exchange remains
responsible for MAC/word agreement before staging; it cannot speak for either
dealer-facing terminal receipt.

**Interface sketch.** Leave `pair_terminal_oracle`, gamma terminal/retirement
callers, and their frames unchanged. Add a private opt-in branch alongside
the oracle in `gamma/gate_up.rs`; share the completion logic through
`STAGED`. Use separate dealer and evaluator owner types with private fields
and consuming transitions (names below are design names):

```text
AcceptedGamma + ExpectedPair -> StagedDealerPair
PendingGamma  + ExpectedPair -> StagedEvaluatorPair<Role>
StagedDealerPair    .acknowledge(self) -> AcknowledgedDealerPair
StagedEvaluatorPair .acknowledge(self) -> AcknowledgedEvaluatorPair<Role>
AcknowledgedDealerPair    .consume(self, OpaqueIssuer) -> SuccessorResult
AcknowledgedEvaluatorPair .consume(self, OpaqueImporter<Role>) -> SuccessorResult
```

Both branches hold the original `PairPermit` through the handoff, including its
inline dot storage, original gamma tiles, predecessor and leases. “Original”
means the same owner and allocations; moving an inline Rust owner need not
preserve its stack address. `ExpectedPair` comes from each principal's local
admitted schedule. `OpaqueIssuer` and `OpaqueImporter` are sealed, bound
capabilities, not callbacks with access to raw words. Only the private
successor implementation may borrow the pair in-owner for one use. No raw
accessor, word-vector repack, oracle return, replacement owner, or evaluator
access to dealer masks. The evaluator's acknowledged type means it has
accepted the dealer's post-ACK authorization, not merely that it sent an ACK.

**Binding.** Before pair READY, each principal independently checks its actual
gamma owner against the locally expected `GammaSchedule` (including gamma
issuance, output wire, source, guard, table/gamma commitment, and tile
coverage). Check request/plan/session, norm site, row index, consumer and use
ordinal via `row_key`; pin gate then up descriptors with their output sites,
wires, lane, Q24 format and native consumer contract. Reserve before scanning
coefficients. Recompute coefficient and numeric certificate bindings from the
same ordered rows; compare against the local pin from `2f343544`, not a digest
learned from the peer or from the resulting words. Derive a fixed-width,
domain-separated admission digest over the existing pair binding, the ordered
descriptor bindings, numeric certificate, and locally scheduled successor
issuance. The latter is fresh, nonzero and distinct from predecessors; bind
the opaque successor material to the digest and expected role. No masked
word, mask, or private-word digest is sent to the dealer as proof of receipt.

**Ordering and ownership.**

1. Existing pair prefix: the dealer validates both READYs before either
   GRANT; evaluators finish MAC/peer agreement before their own `STAGED`;
   dealer validates both `STAGED` before either post-stage send.
2. The opt-in branch sends a distinct `PAIR_FINAL` control record on both
   original endpoints (no legacy marker in this branch). Evaluator validates
   its exact digest, role and state before sending `PAIR_ACK`. It retains
   custody and waits. Neither `PAIR_FINAL`, local ACK send, nor `STAGED`
   authorizes material use.
3. Dealer reads exactly one `PAIR_ACK` on each original endpoint, validates
   the kind, local expected digest, role, state and live deadline for each,
   and forms a private bilateral receipt token only after both pass. A bit
   for each endpoint is sufficient; a count or a receipt supplied by the
   other endpoint is insufficient. Inside `consume`, only the bilateral
   dealer type can send `PAIR_ADMIT` on both endpoints and enter the opaque
   issuer, in that order.
4. Each evaluator validates its role's `PAIR_ADMIT` after its own ACK and
   spends its pending owner once. It can enter the opaque importer only for
   material authenticated by the successor contract to that exact admission
   and role. A failed second `PAIR_ADMIT` send returns before issuer entry;
   the first evaluator may have seen authorization but cannot start without
   the material. A successful send is not proof of delivery, and this
   barrier does not replace successor completion/publication rules.

**Refusal and retirement.** Spend the scheduled one-use slot before the first
pair I/O. The retained owner enforces local linear use; the request scheduler
must also prevent recreating the same slot from a fresh owner or endpoint.
A wrong or stale record fails the active transition;
never search past it, retry, reconnect, or accept an ACK out of phase. A
duplicate from role 0 cannot satisfy role 1, and a fresh transport attempt
cannot restore the burned slot. After both finals arrive, loss of role 1 ACK
leaves role 0's receipt recorded but produces zero `PAIR_ADMIT`, opaque issuer
calls, native material bytes or evaluator starts. Return on EOF/deadline and
retire both dealer endpoints; evaluators retire on EOF or that same deadline.
There is no synchronous cross-principal rollback guarantee.

Keep the predecessor and leases inside the owning guard across every
fallible step. In retirement, zeroize inline dots before their pair charge
can refund; drop original tiles (each destroys its zeroizing backing before
its native lease), then gamma lease, then predecessor/endpoint custody and
finally pair lease. Redeem only inside the successor owner, which retains the
guard until its last use; no returned result may borrow the guard. Re-quote
actual owner/transition layouts and the maximum simultaneous frame scratch
before implementing, retain the existing 3,584-byte static coefficient
charge once per principal, and check the ledger at destruction/refund seams,
not only after return.

**First generated checks.** Trace the `FINAL → ACK → ADMIT` records with an
opaque counting issuer/importer and no native material. Require one issuer
entry and one import per role on success. Inject second-ACK loss after both
finals arrive, swapped-role ACK, old issuance, duplicate-role ACK, wrong
descriptor/certificate, and deadline expiry after the first ACK; assert
zero issuer entries and both role owners retired on each refusal. Observe
original tile identities and zeroization before lease refunds on success
and late abort. The latest native selectors and existing terminal loss
fixture remain independent of these checks.

### Required refresh before native material

The independent mask audit rejects direct reuse. On the original terminal
rows, every coefficient in both rows is odd, so the two projected masks
have equal parity even after reduction to ring40. The numeric certificate
for separate ingress rows proves signed input bounds only; it does not
certify any mask distribution. The native supplied-mask callback accepts
words without proving independence or predecessor authority, and the native
packet import checks its native context while leaving monotonic admission
to the caller. Neither is permission to reuse the projected masks.

The opaque issuer must use fresh, mutually independent gate/up ring40
roots `S`, independent of predecessor masks and other issuances. Reuse the
algebra of `Projection::project` and `Client::prepare_public_projection`
in `public_projection.rs`, without reusing that path's generic correction
packet as authority. In ring40, write `P` for the dealer's projected masks,
`Z` for the unmasked Q24 pair, and `M = Z + P` for the evaluators' common
masked pair (reduce each original ring50 word to ring40 at use). The
dealer computes `C = P − S`; locally subtracting `C` gives each evaluator
`M − C = Z + S`, the input to native material keyed to `S`. This identity
proves arithmetic equivalence only. The signed guard checks still apply to
`Z` under the independently pinned numerical certificate.

| Principal | Local data and permitted transfer |
| --- | --- |
| Trusted dealer | Holds original `P` under its `PairPermit`, generates `S`, and derives `C` and native role-local material. After the bilateral ACK barrier, sends each authenticated role only its bound correction envelope and its own opaque material. Receives control receipts only, never `M`, `Z + S`, or a digest of either. |
| Evaluator 0 or 1 | Holds its original common `M` under its own `PairPermit`. Receives only its role's correction envelope and opaque material, verifies its exact admission digest, role and freshness, then applies the correction in its private, charged ingress path. Never receives raw `P` or `S`, the other role's envelope or keys, or a dealer owner. |

The correction words are the same for both roles because they start with
the same `M` and must reach the same masked native input; envelopes and
native material are role-bound, not interchangeable. Bind correction and
native material together under the same request, predecessor pair, numerical
certificate, successor issuance, native context and role. Spend the admission
once and burn all correction and native material on refusal, timeout or
partial delivery. Missing second terminal ACK still gives zero draws for
successor roots, zero correction/material issuance and zero evaluator starts.

The remaining blocker is a **separate combined-transcript review**: check
each permitted principal's complete view across the correlated predecessor
masks, refreshed correction, native keys/messages, and abort/replay paths.
Fresh roots and the algebra alone are not a privacy proof for that view.
Role-local refresh storage, packets, and native state also need an explicit
overlap quote and in-owner destruction-before-refund checks; the numerical
certificate and original pair custody requirements remain independent.
The ACK barrier can be checked with a stand-in, but protected native ingress
requires the reviewed refresh and bound one-use issuer/importer.

### Generated acknowledgment stand-in

The Unix test-only pair continuation shares the existing prefix and owns the
same charged `PairPermit` through completion. Its dealer callback takes no
words or material and runs only after `FINAL → ACK → ADMIT → DELIVERED`:
both roles return an authenticated `DELIVERED` on their original links
after validating `ADMIT`. A completed control write alone cannot invoke the
callback. Evaluators hold the owner until dealer endpoint retirement after
delivery; the dealer holds it through the callback. There are no successor
mask/key draws, correction bytes, native ingress, or oracle outputs.

**Native result (2026-12-11).** Frozen `317dde0f7056248e549cb6109edc21fceac3ad32`
passed this exact selector, separate from all frozen terminal selectors:
`masked_wire_reference::public_projection::residual_floor::row_energy::retained::owned::process::fixture::generated_pair_successor_waits_for_both_acknowledged_deliveries`.
One offline Rust 1.85.1 invocation (`-j1`, `--exact --test-threads=1`)
returned Cargo status 0: one test passed in 1.28 seconds, covering five cases.

| Case | ACK | ADMIT | DELIVERED | Dealer callback |
| --- | --- | --- | --- | ---: |
| Success | `11` | `11` | `11` | 1 |
| Second ACK lost | `01` | `00` | `00` | 0 |
| Second ACK wrong role | `11` | `00` | `00` | 0 |
| Second ACK wrong binding | `11` | `00` | `00` | 0 |
| Second DELIVERED lost | `11` | `11` | `01` | 0 |

Role 0 is the low bit. The ACK trace counts frame arrivals, including an
invalid second frame before rejection. Success entered the callback with
both validated receipts and the original dealer permit still live and
charged. On all five cases the dealer and both evaluators verified original
tile identity, zeroized pair dots, native tile destruction/refund before
gamma wrapper refund, and the exact outstanding pair charge at that seam
(including 3,584 packed coefficient bytes). All ledgers returned to zero;
both evaluator children were reaped per case, with zero post-gamma material
bytes and no oracle files. `DELIVERED` acknowledges a control record;
neither it nor the counting callback demonstrates protected import.

The ordinary log is `target/sigma-317dde0f-native.log`. Sampled aggregate RSS
peaked at 1,917,992,960 bytes during build/link and 79,872,000 bytes during
the test. Launch availability was 10.7923 GiB; the sampled minimum was
10,072,293,376 bytes. Peak and final swap-used deltas were 0 bytes; peak
and final Mach `Swapouts` deltas were 0 pages. After cleanup, availability
was 11.4592 GiB with normal pressure. Fixture temp was empty; native
processes, detached worktree registration and both scratch paths were
verified gone. The exclusive slot was released.

### Generated one-use mock import

**Native result (2026-12-11).** Frozen `55cb53553361854392964fcbb79bbf4b727ec343`
passed this exact selector once under offline Rust 1.85.1 (`-j1`,
`--exact --test-threads=1`); Cargo status was 0 and libtest reported one
pass in 2.42 seconds:
`masked_wire_reference::public_projection::residual_floor::row_energy::retained::owned::process::fixture::generated_pair_successor_imports_one_opaque_mock_token_per_role`

| Case | ACK | ADMIT | DELIVERED | Dealer callback | Token writes | Accepted mock imports |
| --- | --- | --- | --- | ---: | --- | --- |
| Success | `11` | `11` | `11` | 1 | `11` | `11` |
| Prior-issuance role-1 ACK replay | `11` | `00` | `00` | 0 | `00` | `00` |
| Role-1 descriptor mismatch | `01` | `00` | `00` | 0 | `00` | `00` |
| Role-1 certificate mismatch | `01` | `00` | `00` | 0 | `00` | `00` |
| Deadline expires after ACK 0 | `01` | `00` | `00` | 0 | `00` | `00` |
| Second ADMIT send fails | `11` | `01` | `00` | 0 | `00` | `00` |
| Malformed role-1 DELIVERED | `11` | `11` | `01` | 0 | `00` | `00` |
| Role-0 token on role-1 endpoint | `11` | `11` | `11` | 1 | `11` | `01` |
| Role-1 payload byte changed | `11` | `11` | `11` | 1 | `11` | `01` |

Role 0 is the low bit. The dealer reads a recognizable ACK before
validating it, so `11` includes the stale role-1 ACK. The malformed
`DELIVERED` is rejected and its altered kind does not count in the trace.
Both evaluators stage their own admission before pair I/O and burn it before
validating the received role and exact payload bytes. Every complete token
read also checks that replaying the same bytes on the spent slot yields
`Consumed`, including after failed validation.

Late role-1 corruption leaves role 0's local mock import accepted. The
dealer returns `Ok(None)` after both token writes because `DELIVERED`
acknowledges the earlier `ADMIT` record; it never confirms import. All nine
cases check original backing identity, destruction before lease refunds, zero
final ledgers, zero successor material bytes, and no oracle files. This proves
one-use mock custody and no output. It does not prove atomic import,
bilateral import completion, or protected ingress.

The log is `target/sigma-55cb5355-native.log`. Observer syntax check and
smoke passed; fresh launch availability was 10.2408 GiB with 42.6566 GiB
disk and normal pressure. Build/link took 51.12 seconds and peaked at
1,859,715,072 sampled aggregate RSS bytes; fixture peak was 77,627,392 bytes.
Minimum availability was 8,650,768,384 bytes. Peak and final swap-used deltas
were 0 bytes; peak and final Mach `Swapouts` deltas were 0 pages. All evaluator
children were reaped. Fixture temp was empty; owned native processes,
detached worktree registration, checkout and disposable target were verified
gone (`retired=True`). Post-cleanup availability was 10.7283 GiB with
42.6582 GiB disk and normal pressure; the exclusive slot was released.

**Next generated proof: gate successor use on both import receipts.**
Extend the same one-pair fixture with public bytes and a counting successor
callback. Reuse `control::frame`/`receive` on the original authenticated
role endpoints, the `ManagedRequest` one-use admission pattern, and the
conditional-output mailbox pattern in `typed/linear_activation/roles.rs`:
local completion retains a private owner and grants no use by itself. Pin
each role's expected context independently at local schedule admission:
pair and issuance, ordered descriptors, certificate, a generated nonce, and
the expected digest of its exact fixture payload. Never recover those
expectations from the incoming record. Burn the role's slot before
validation and retain the original backing with its lease in the staged
mailbox through import or abort.

An evaluator returns a distinct role-bound `IMPORTED` receipt only after
consuming and validating its record. Bind the receipt to the same local
admission and exact public payload digest; include no private word, mask,
or digest of masked values. The dealer's one-use successor permit may enter
the counting callback only after validating both exact `IMPORTED` receipts.
Success must show one import per role and one successor use. Keep the
late-corruption case (only role 0 imports) and add loss of the second
`IMPORTED` receipt after both local imports, plus stale or wrong-role receipt
substitution. Each fault must give zero successor use, no reissue or
publication, and retirement of any staged owner before refund. This tests an
authorization barrier without assuming that remote local imports roll back
atomically.

**Receipt-barrier native result (2026-12-11).** Frozen
`73840c0e535705a126af4f644e479ad11f00ac14` passed:
`masked_wire_reference::public_projection::residual_floor::row_energy::retained::owned::process::fixture::generated_pair_successor_requires_both_import_receipts`
One offline Rust 1.85.1 invocation (`--locked --offline -j1`,
`--exact --test-threads=1`) returned status 0: one parent pass in 1.81 s,
with seven cases and 14 evaluator completions. The `55cb5355` nine-case
qualification remains separate.
Both roles pin the generated nonce and exact public payload digest locally;
the underlying admission already binds pair, ordered descriptors, certificate
and issuance. The staged owner is the existing `PairPermit`, which retains
the original backings and their charges until marker/EOF or abort. Receipts
use the same fixed role endpoints and exact control-frame matcher.

| Case | Token writes | Local imports | Validated `IMPORTED` | Successor markers |
| --- | ---: | ---: | ---: | ---: |
| Success | 2 | 2 | 2 | 1 |
| Wrong role | 2 | 1 | 1 | 0 |
| Mutated payload with a matching tag | 2 | 1 | 1 | 0 |
| Second receipt lost | 2 | 2 | 1 | 0 |
| Second receipt stale | 2 | 2 | 1 | 0 |
| Second receipt duplicated | 2 | 2 | 1 | 0 |
| Second receipt expired | 2 | 2 | 1 | 0 |

The stale receipt is captured from an earlier successful issuance; the
duplicate is the current role-0 receipt substituted on role 1's endpoint.
Expiry rejects the second receipt before validation even after a complete
read. Exact token replay and dealer release reentry encounter a spent slot.
The sole marker is a public fixture control record; no real material or
oracle output is produced. Successful local imports can precede failure
of the bilateral barrier, so this still gives no atomic import guarantee.
Every case checked backing identity, dot zeroization, destruction before
refund and zero final ledgers.

Log: `target/sigma-73840c0e-native.log`. Observer syntax and smoke passed;
fresh preflight had 10.2872 GiB available, 40.4739 GiB free disk and normal
pressure. Build/link took 50.65 s, with sampled aggregate RSS peak
1,786,298,368 bytes; fixture peak was 81,444,864 bytes. Minimum available
memory was 9,375,825,920 bytes. Peak and final swap-used and Mach `Swapouts`
deltas were all zero. Fixture temp was empty; owned processes, detached
checkout and worktree registration, and disposable target were verified
gone (`retired=True`). The exclusive slot was released.

### Smallest native successor seam for independent review

- **Request and transport owner.** Extend the opt-in branch in
  `retained/control/coordinate/truncation/index/inverse/normalization/gamma/gate_up.rs`
  (paths relative to `public_projection/residual_floor/row_energy/`).
  `acknowledgement.rs` already binds the pair to its schedule and issuance;
  the owning `PairPermit` holds the role-local predecessor and lease.
  Keep the original pinned `ControlLink` endpoints and shared absolute
  deadline; use `send_material`/`read_material` for bounded private bytes
  and exact control records for state transitions. Follow `ManagedRequest`'s
  `take()` pattern on each role. Authentication comes from the trusted
  endpoint contract; packet checks or a payload hash alone do not provide it.
- **Native issuer and importer.** In `masked_wire_reference.rs`,
  `issue_reference_inner` draws the actual native nonce and uses the supplied
  input roots to create both parties. A private dealer continuation can use
  that seam with newly drawn independent gate/up ring40 roots and derive
  the correction from the original dealer `PairPermit` as described above.
  Use `masked_wire_reference/transport.rs::export_party` to consume each
  fresh native party into its zeroizing role packet. The packet already
  carries native binding, nonce, role, layout and lanes.
  `import_party_with_material` checks length, encoding, role and context
  but takes its nonce from the packet and delegates replay prevention to
  its caller. Wrap it at the private role owner; do not make raw import or
  `Party::start` the authorization boundary.
- **Exact admission.** Pin request/position, predecessor pair and issuance,
  ordered descriptors, certificate, native context, layout, encoding, lane
  count and endpoint role at local schedule admission. After both `DELIVERED`
  receipts, the issuer can mint one authenticated, role-local commitment
  to those pins, the actual issuer-generated nonce and the exact canonical
  correction and native packet bytes (including lengths). The fresh nonce
  and byte commitment come from that phase-bound issuer record, not from the
  incoming payload, and cannot overwrite local pins. Spend the one-use role
  slot before payload validation; check exact bytes and native header nonce
  against the accepted commitment before invoking native import. Keep
  correction/key commitments confined to their authorized role and dealer;
  send no masked input, or digest of it, back to the dealer. Only a staged
  imported owner can acknowledge `IMPORTED`; require both distinct bound
  receipts before granting successor use.
- **Charged ownership.** Quote actual simultaneous dealer root/client,
  correction, export scratch and serialized key storage; quote evaluator
  receive scratch, zeroizing correction and refreshed input, decode scratch,
  and imported key/state overlap. Reserve before draw, allocation or read
  and retain original pair and new backing charges across each fallible
  step. Retire bytes and owners before their leases refund; burn unused
  material on send failure, EOF, deadline, rejection or abort. A spent
  slot cannot be reopened by retry or reconnect. Verify destruction order
  at refund, with success and partial import observed separately.

**Combined-transcript obligations.** Review complete views for the trusted
dealer and each single evaluator under the stated non-collusion assumption.
Include predecessor gamma and pair messages, cross-branch mask parity,
correction and refreshed masked input, native role key bytes (including
seed/tape if seeded), all native rounds and outputs, and commitments and
receipts. Show fresh roots independent across branches, lanes and issuances,
with no recovery of old or new roots or hidden values from an evaluator's
joint view. Check that dealer learns no evaluator words or value-dependent
digests, and that peer or observer sees no unauthorized material. Include
length, timing and failure leakage; cross-role swaps, cross-issuance mixing
of correction and keys, truncation, replay/reconnect, second-send failure,
and late loss after local import. Establish one-use burn, bounded retirement,
and withholding of successor use and output even if one local import
succeeded. The mock demonstrates the control barrier only.

**Next proof, subject to independent review.** Review the private owner,
exact frame/commitment layout, charge quote and combined transcript before
authorizing real correction/key delivery. Use one generated pair of
896-input dots and one native lane, with no trained or compiler route.
Keep both frozen fixtures; add a separate process-separated selector using
the existing full native encoding and one private staged correction/key
owner per role. Verify exact refreshed-input arithmetic in a fixture oracle,
actual nonce and byte binding before import, and two receipts before a
single successor authorization; stop before native evaluation and output.
Separately mutate role, correction bytes, key bytes and nonce, splice in an
earlier authentic issuance, and lose the second receipt after both imports.
Assert the expected importer/receipt/authorization counts, no re-entry or
start, and destruction-before-refund with exact charge tracking. This proof
would qualify custody and binding only; protected integration remains held.

#### Frozen generated-lane review packet

The test-only definitions are in
`crates/pllm-garble/src/masked_wire_reference/transport/sigma_successor_review.rs`.
They freeze the layout, quote and fault expectations; no issuer or delivery
hook is wired. The profile is one lane, `Unfused`, `Full`, with the existing
two 896-input dots. Counts below are proposed assertions, not run results.

**Wire and state.** After both `DELIVERED` records, reserve dealer overlap,
draw fresh independent gate/up ring40 roots once, and derive the correction
and both role packets from that one native issuance. Send on the original
private authenticated `ControlLink` endpoints, in role order: offer, exact
body, then receive that role's `IMPORTED`. No control-link replacement,
public digest, or peer forwarding. All I/O uses the original deadline.

| Offer (`PLLMSO01`) offsets | Field |
| --- | --- |
| `0..8` | kind/version |
| `8` | endpoint role (0 or 1) |
| `9..41` | role-specific admission digest |
| `41..73` | actual native issuer nonce |
| `73..77`, `77..81` | correction and key lengths, `u32` LE, exactly 16 and 722 |
| `81..113` | SHA-256 commitment to header prefix and exact body |

Use distinct NUL-terminated SHA-256 domains
`pllm.sigma.generated.native-admission.v1`,
`pllm.sigma.generated.native-payload.v1`,
`pllm.sigma.generated.native-imported.v1`, and
`pllm.sigma.generated.native-marker.v1`. Admission hashes, in order:
existing acknowledged pair binding (including request/position, source,
predecessor issuance, ordered descriptors and certificate), native context
(`plan`, `session`, `operation`, `first_tensor_index` as `u64` LE), one-byte
Unfused tag `0`, one-byte Full tag `0`, lane count as `u16` LE, and role byte.
Each evaluator compares against independently scheduled pins. The private
113-byte offer is the issuer's commitment on that role's authenticated
endpoint. Payload commitment hashes offer bytes `0..81`, then two canonical
ring40 words (gate then up, each `u64` LE with high bits zero), then the
722-byte `PLLMMK01` packet. Refuse lengths before allocation; read exactly
738 body bytes. Spend the locally scheduled slot and reserve its quote
before reading the offer. Compare accepted offer, payload commitment, live
deadline and packet header (including its nonce at `40..72`) before import.
No importing on a partial read. A replay or re-entry cannot spend again.

`IMPORTED` uses the existing 41-byte exact control format: kind `PLLMSI01`,
role, then SHA-256 over the imported domain and that role's full offer.
Send only after native import succeeds and the original pair and imported
owner are both charged in staging. The dealer validates each receipt on its
pinned endpoint and records distinct role bits. The sole marker is a
`PLLMSX01` frame to role 0 with a digest over the marker domain and role 0's
full offer; issue it only after both role bits and final deadline check.
Do not include role 1's private commitment in that marker. Role 1 waits
for endpoint retirement. Neither side calls `Party::start` or publishes an
output. This marker tests the dealer's authorization transition, not
bilateral start or distributed commit.

**Incremental peak and leases (logical bytes).** The unfused profile has
5,162 encoded key bits (646 body bytes) per party and a 76-byte native
header. Use the existing *combined* one-lane native allocation estimate
of 156,416 bytes conservatively at each principal, without halving it.
It covers native issuance/client/state or decode/import overlap for this
quote, subject to reviewing actual capacities and transient allocations.
Add the following full increments to each principal's existing live
`PairPermit`/predecessor ledger; the 3,584-byte packed coefficient charge
stays once per principal.

| Charged component | Dealer | Each evaluator |
| --- | ---: | ---: |
| Native allowance (including issue or import/decode) | 156,416 | 156,416 |
| Both exports and one encoder scratch / one exact receive buffer | 2 × 722 + 646 | 738 |
| Correction / refreshed input words | 16 | 16 |
| Offer and control storage | 2 × 113 + 3 × 41 | 113 + 2 × 41 |
| Additional heap allowances (64 per allocation) | 192 | 64 |
| Additional private inline/transition scratch allowance | 4,096 | 4,096 |
| **Incremental reserved peak** | **163,159** | **161,525** |

These are conservative, conditional reservation targets, not measured
peaks. The prior-issuance splice additionally holds one packed 851-byte
copy (113-byte offer and 738-byte body) in one zeroizing owner, plus 64
bytes logical allocator allowance: **915 bytes**, reserved before capture
and held across requests. The dealer's overlap for the splice is therefore
**164,074 bytes** above the live pair ledger. Send borrowed slices of the
saved copy; do not clone it. Ordinary sends borrow the correction words
and serialized packet without building a second contiguous dealer body.
Requote if the fixture or link adds any extra buffering. Each evaluator
still uses one 738-byte receive owner.

Full export now counts encoded bits before writing, checks the native quote
and preallocates its zeroizing encoder body (646 bytes here). The separate
722-byte output packet remains live during the copy. Both long DPF key
vectors reserve `bits - 7` `Correction` entries; both issuer `Select`
vectors reserve `affine.len()` two-word rows. `Shift` assembles its two
owners directly as an array. No wire bytes or randomness order change.
The pure reserved-writer fixture pins byte parity and stable pointer and
capacity across all 5,162 bits. Seeded export, evaluation frames, and
unrelated layouts outside the proposed proof retain their existing paths.

Before delivery, review concrete owner sizes and actual capacities against
the quote, including native client buffers, both expanded key vectors and
nested capacities, decode locals and both packet buffers. Full decode
reads directly from the receive slice; already-decoded corrections drop
with their key on error, and partial DPF roots/seeds and fixed decoded
coefficient arrays use zeroizing owners. No staging receipt may precede
ownership transfer. Hold the refresh lease until export scratch and
packets (including unsent role 1), the saved splice copy under its own
lease, partial receive buffers, failed decode allocations and staged
native party/input all retire. On failure, observe the ledger before
destruction, after destruction while charged, and after refund. Preserve
original dots zeroization and tile destruction before native/gamma/pair
refunds. These checks remain outstanding for the process proof.

**Codec correctness and resource evidence (`319a3f3d`).** At frozen
`319a3f3dde1030b634ebae8895ca73ad9985fb0e`, two separate locked,
offline Rust 1.85.1 `cargo test -p pllm-garble --lib -j1` invocations
with `-- --exact --test-threads=1` each exited zero with exactly one pass,
zero failures and zero ignored:

| Exact selector | Correctness | Sampled aggregate test-phase RSS |
| --- | --- | ---: |
| `compact_dpf::tests::truncated_second_control_bit_retires_partial_correction` | Pass: second-control refusal and partial-correction wipe | 33,193,984 bytes |
| `compact_dpf::tests::reserved_bit_writer_preserves_bytes_without_growing` | Pass: byte parity and stable writer storage | Missing; libtest exited between samples |

The build/link sampled aggregate peak was 1,904,754,688 bytes; the second
invocation's pre-test peak was 44,023,808 bytes. Minimum available memory
was 9,842,360,320 bytes. Swap-used peak/final deltas were 0/−8,388,608 bytes;
Mach `Swapouts` peak/final deltas were 0/0. The fixture temp directory was
empty, and owned processes, detached worktree registration, checkout and
disposable Cargo scratch were verified retired before releasing the sole
native slot. The ordinary log is `target/sigma-319a3f3d-native.log`; the
observer stopped with `Missing phase RSS sample`. Its second fixture
`0` is an unset sample, not zero RSS. Both correctness passes stand;
the resource packet is unqualified. No retry.

**Supplemental exit RSS for sub-sample tests.** Independent review
`ctx_11abfc398db4` cleared only a separately labeled Darwin exact-child
lifetime high-water mark. The existing raw synchronous `UsagePopen` in
`python/pllm/runtime/process_usage.py` uses exact-PID `wait4` in both
CPython 3.11–3.13 wait paths under Popen's original wait lock. Pin a
supported Darwin CPython and the raw `Popen` path; no multiprocessing,
asyncio, second reaper, or `wait4` on the outer timeout/Cargo process.

For a future separately reviewed run, the minimal Cargo path is a target
runner that launches Cargo's exact libtest directly through that owner.
Bind the canonical binary path to the frozen checkout's disposable Cargo
artifact, check the argv against the pinned selector and exact test flags,
and bind the returned birth PID to that path/argv and the same-PID
terminal wait. Inherit the existing timeout process group without a new
session, forward the child's terminal status, and retain the normal
sampler and deadline. Check exactly one named pass, exit zero, same-child
usage and retirement of the child, runner and whole owned group before
releasing scratch. If identity, terminal usage, or child-free attribution
cannot be established, do not report an exact-child scalar. Both current
selectors are child-free by source inspection.

Report Darwin `ru_maxrss` in bytes as process lifetime high-water. For a
child-free selector it covers that exact libtest; generally `wait4` can
include reaped descendants and reports a maximum individual, not the
simultaneous aggregate. This scalar cannot fill a missing live sample,
establish continuous aggregate coverage, or change the spent packet.

**Live observation blocker.** No supported handshake is wired in the
current Cargo/Popen runner or observer. A pre-exec latch samples the
runner; signaling after ordinary launch races a sub-sample libtest.
The smallest platform candidate is Darwin's documented
`POSIX_SPAWN_START_SUSPENDED` on the actual libtest executable. A
separately reviewed sole owner would confirm the stopped PID, verify the
loaded image and timeout group, wait for the existing aggregate sampler
to acknowledge that PID in a normal-cadence sample, then send `SIGCONT`
within the unchanged deadline and collect terminal status. The stopped
image sample is launch readiness only and does not establish a live
execution peak. This flag is not exposed by the current raw Popen path;
it needs review of a distinct launch/reap path, timeout and stopped-child
retirement, and whether a pre-user-code live sample meets the gate.
Until that review, there is no supported way here to guarantee the
required live sample without changing the test or the measurement path.

**Process fixture cases.** Keep the original nine- and seven-case selectors.
For each new case, check dealer and evaluator owner destruction and zero
ledgers at exit. Inject faults only on role 1, after role 0 imports and its
receipt is accepted. Both role slots are spent in every case; exact replay
and dealer re-entry change no counters. Use the earlier authentic same-role
offer/body for the issuance splice. For nonce mismatch, keep the accepted
offer nonce and change the native header nonce, recomputing the fixture
commitment to exercise the explicit nonce comparison. Expire after a
complete second body read but before validation; truncate after accepting
the second offer and before the last key byte.

| Cases | Native import entries / staged | Accepted receipts | Markers |
| --- | ---: | ---: | ---: |
| Both exact | 2 / 2 | 2 | 1 |
| Wrong role; changed correction; changed key; mismatched nonce; prior issuance splice; truncated second body; second-body expiry | 1 / 1 | 1 | 0 |
| Lost second receipt after successful staging | 2 / 2 | 1 | 0 |

Assert zero starts and oracle publications throughout. Keep role 0's
already-accepted local import visible in late failures. Review provenance
and the combined transcript—including failure timing and exact partial
delivery/retirement views—before protected integration. This packet stages
source and expectations for review; it does not authorize real delivery.

#### Distinct generated BF16 source profile

`benchmarks/research/sigma_gate_up_envelope.py::generated_source_profile`
recomputes the BF16 gamma (`7d58693a` in Q12), both 896-input gate/up
envelopes and certificate `e306bf09`. The Rust source test at `pair_binding`
checks the actual ordered `PairPermit` operands against the 48/128 bounds
and certificate before staging. It rejects either out-of-envelope branch
and an in-range coefficient substitution. The existing acknowledgement
profile (`d11f98f2` gamma) and its control roots stay frozen.

The local range discriminator uses independent BF16 and ordered Q12 pins
for nonzero O and down matrices, both `[896,1]`. `admit_retaining` checks the
original pinned `AttentionValues` owner and four original skip masks, a
fixed 48/128 down quote, and exact coefficients before O output issuance.
The test oracle checks retained, unfloored Q24 at three lanes. Down headroom
accounts for up to 780,140,544 Q24 before the residual add. This discriminator
does not create replacement gate/up owners to drive down.

Both generated discriminators passed at `ed97177e` with Rust 1.85.1:

```sh
RUST_MIN_STACK=8388608 cargo +1.85.1 test --offline --locked -j 1 \
  -p pllm-garble --lib distinct_source_ -- --test-threads=1
```

**Logical overlap.** Range preflight temporarily holds a 7,168-byte down
sum vector and one tile descriptor vector in `TiledProjection::new`; both
retire before typed O issuance. Public fixture coefficient arrays are live
through admission (14,336 bytes combined in decoded ring form); that is
fixture stack storage, separate from the arithmetic ledger. Retention
keeps 7,168 additional bytes per principal live while the first norm borrows
the very same Q24 backings, plus the dealer's attempt lease. The refund
assertion observes these leases after backing destruction and before refund.
Native refresh would add the frozen 163,159 dealer / 161,525 per evaluator
increments to the **entire** live pair and predecessor ledger (plus 915 on
the dealer for the splice case). These are logical quotes, not RSS.

**Deferred down admission.** The distinct BF16 range profile retains a
charged down schedule with the original O+skip request and rejects the
legacy diagnostic roots at admission. The schedule binds the request and
row, original typed input identities, profile, exact down coefficients
and gate/up bounds before O output issuance. Its lease stays charged
while the original Q24 backings retire.

**Unwired owner seam.** The local typed O+skip completion exposes
`LocalGeneratedEnergy`, while the process-separated gamma path builds its
`PairPermit` from a separate role-local control predecessor. There is no
handoff carrying the exact typed O+skip issuance from the former into the
latter. Matching public positions or profile hashes cannot establish
that provenance. The terminal oracle returns diagnostic words after
retiring the permit, and the acknowledgement path retires it after mock
import. Neither can supply an owning post-norm pair to the deferred
schedule. The missing interface is a role-local transfer carrying the
original issuance through gamma and retaining the projected Q24 permit
until it can be consumed by the reviewed successor. Separately, the native refresh
needs an owning transition from the dealer permit's two projected masks to
independent ring40 roots and canonical `P−S`, plus an evaluator transition
from the common masked dots to a staged `Party` and refreshed input under
one spend-and-retire owner. `transport::import_party` parses keys but
explicitly leaves monotonic admission to its caller; it cannot yield a
receipt by itself. Review that ownership and charge transfer, the private
delivery transcript, and burn-before-refund on late role-1 failure before
wiring real `IMPORTED` receipts or a successor marker. Frozen mock
`DELIVERED`/callback hooks do not implement this seam.
