# Generated FuseFSS RMS exact-energy candidate

`exact_energy_reference.py` models a separate candidate predicate: accept signed
A50 inputs iff `sum(x²) + 1 < 2^49`, otherwise zero the whole row and clear
request validity. Accepted inputs retain the existing reciprocal bucket and
both signed Q12 floors. Inverse-product and affine signed-ring checks still
apply. The fixture models fixed two-row traversal, private feedback's token
index, and final sticky masking in clear; it proves no transport or MPC claim.
The existing checked profile still uses its digest-bound coordinate guard.

## Prefer source proof

`source.rs::Tensor::maximum_row_energy` supplies a certified exact maximum over
the complete immutable embedding table. A bound at most `2^49 - 2` proves energy
admission for every possible lookup, including token zero in the inactive row
and every reachable private feedback token. No value-opening, seed calibration,
new row-energy material records, storage or rounds are needed for a certified
site. The bound must include the entire producer row; masking attention keys
does not exempt padded rows from RMS.

`energy.rs` already seals source-bound row facts and propagates them through the
semantic program. `Program::norm_row_energy` validates the actual predecessor
before reading its fact, but the checked profile **then** clips it by the guard
bound. That clipped fact cannot prove the guard redundant. A new profile needs
an unconditional certificate per RMS predecessor over both full-prefix phases,
including residuals that depend on padded queries; provenance must exclude the
very predicate being elided. It must separately admit the reciprocal-product
and affine ranges and bind the proof, program/profile, source and geometry.
No all-site certificate for the pinned source was established here, and exit 91
does not locate a particular row or RMS site.

## Protected alternative and component prices

Unrestricted width-896 rows need 108 unsigned bits for `sum(x²) + 1`. The
live composition conversions are limited to 50-bit words. One algebraic decomposition is
`x = lo + 2^25 hi`, with unsigned 25-bit `lo` and signed 25-bit `hi`. Compute
`lo²`, `hi·lo` and `hi²` in widened arithmetic, reduce each component across the
row (each sum fits signed 64), then compose signed shifted terms with protected
carries into the wide nonnegative energy. Secure limb extraction, carry and
comparison, sticky validity, and zero selection still need lowering and prices.
Do not square the original A50 word: e.g. `(2^25)²` aliases zero.

The rejected A59 design applied a necessary coordinate test
`|x| <= floor(sqrt(2^49 - 2))`, then masked before widening and squaring.
Its width-896 sum fits unsigned A59 algebraically. The following historical
component estimates describe that design and the limb alternative; they omit
range checks and do not price the A50 replacement below.

| Direct scalar component | Row | Full 1+2 per RMS site | All 49 width-896 RMS sites |
| --- | ---: | ---: | ---: |
| Row visits (two padded rows × two selections per site) | 1 | 4 | 196 |
| Three-product limb route: product work units / records per holder | 2,688 | 10,752 | 526,848 |
| Limb route: packet bytes per holder | 387,072 | 1,548,288 | 75,866,112 |
| Limb route: encrypted tape bytes per holder, excluding file headers | 494,592 | 1,978,368 | 96,940,032 |
| Limb route: standalone guard extent per holder | 270,336 | 1,081,344 | 69,206,016 |
| Limb route: idealized expanded-wave product rounds, per row plan | 11 | 44 | 2,156 |
| Limb route: corresponding peer bytes per holder | 279,772 | 1,119,088 | 54,835,312 |
| Screened A59 route: square work units / records per holder | 896 | 3,584 | 175,616 |
| Screened route: packet bytes per holder | 129,024 | 516,096 | 25,288,704 |
| Screened route: encrypted tape bytes per holder, excluding file headers | 164,864 | 659,456 | 32,313,344 |
| Screened route: standalone guard extent per holder | 67,584 | 270,336 | 17,301,504 |
| Screened route: idealized expanded-wave square rounds, per row plan | 4 | 16 | 784 |
| Screened route: corresponding peer bytes per holder | 93,264 | 373,056 | 18,279,744 |

These are source-derived **component estimates** for direct one-lane product
instructions, once inputs are ready. Each product consumes one triple share
(24 bytes) and one 120-byte packet envelope per holder; decoder external-AAD
tapes add 40 bytes per record. A standalone guard reserves
`33 * next_power_of_two(2 * records)` bytes; reprice the guard against the
combined whole decoder record count before rounding. The expanded-wave estimate
groups up to 256 products, tagging each 96-byte peer primitive frame with
8 bytes and adding 20 bytes per group. Largest product-only group: 26,644 bytes
per holder. Tensor-v1 lowering and full dependency rounds are unquoted.
Combined standalone tape + guard estimates for two holders at all sites:
332,292,096 bytes for limb products versus 99,230,016 for screened squares.
These omit conversions, checks, mask work, fixed storage and the existing graph;
they are neither net deltas against the old guard nor whole-topology prices.

Expanded product groups are below the 1 MiB frame cap; product counts alone
are below the decoder `2^38` work, 32 GiB material and 8 GiB frame budgets.
This does not establish the 64 MiB combined native live allocation, 8 GiB
sampled aggregate RSS, zero additional swapouts, memory headroom, deadline or
actual scratch fit. A full new quote must use the real tensor-v1 plan, provider
windows and fresh one-use material, and price three source owners, two tapes,
two replay guards, and reserve. Historical pinned topology figures cannot
qualify either alternative. No checkpoint or native execution informed these
estimates.

## Frozen A59 result

`fb9ebeb0` compiled but both Rust tests failed with `Error::Domain` (exit 101)
while building the candidate, before protected evaluation or candidate quote.
The first refusal is `Builder::constant(59, 1)`: Builder, conversions, and
typed comparison descriptors each independently cap widths at 50. Observed
old guard/RMS prices respectively: 48/69 Wavefront rounds; 825,176/393,276
peer bytes per holder; 9,906,128/6,567,040 private bytes across both holders;
8,653,178/8,392,448 bytes of combined Plan/Wavefront reservation. The slot was
released with normal pressure and unchanged swapouts. No width cap was raised.

## Test-only A50 checked tree

Let `E = 2^49 - 2`. At each leaf, rotated unsigned comparisons test
`|x| <= isqrt(E)`. Rejecting a coordinate is necessary: its square alone
would exceed `E`. Mask failing coordinates **before** multiplying their
A50 shares. Each leaf then holds `(exact square, valid)` or `(0, false)`.
For two child energies in `[0,E]`, unsigned A50 addition is exact because
`2E < 2^50`. Compare the parent sum to `E`, AND that result with both child
bits, and select zero energy on failure. Nonnegative terms make overflow
irreversible; an invalid child stays invalid even if masking makes the next
sum small. Carry an unpaired child forward unchanged.

The root valid energy has room for `+1`; on failure the reciprocal receives
safe `S = 1`. The root bit masks coordinates before the generated zero-beta
RMS. The existing sticky AND is separately charged; the request retains both
final token masks and the aggregate release gate. No private branches,
intermediate openings, or reuse of issued material. Logical tree width 896
is distinct from request padding: all four visits per site still count,
including token-zero padded rows.

| Scope | Old records/holder | Checked tree | Certified bypass |
| --- | ---: | ---: | ---: |
| One generated row | 10,137 | 14,613 | 3,865 |
| One RMS site, fixed 1+2 | 40,548 | 58,452 | 15,460 |
| 49 sites, 196 visits | 1,986,852 | 2,864,148 | 757,540 |

Static prices from actual primitive layouts: one nontrivial unsigned A50
comparison includes two DCF queries and B2A (two records, 3,120 packet bytes,
280 ungrouped frame bytes per holder, 5,456 private bytes across holders).
A50 select costs one record, 144 packet bytes, 96 ungrouped frame bytes and
48 private bytes across holders. The tree replaces each existing membership
merge with one compare and three selects. One additional coordinate select
per leaf completes the net delta: `895` comparisons and `2,686` selects, or
4,476 records, 3,179,184 packet bytes per holder, 508,456 ungrouped frame
bytes per holder, and 5,012,048 private bytes across holders per row. Old and
tree totals include the same sticky AND. The conditional certified route
elides the whole guard and leaves prior sticky state unchanged. Compared to
bypass, tree adds 10,748 records, 9,157,296 packet bytes per holder, and
14,918,224 private bytes across holders per row: 2,687 nontrivial compares,
5,373 selects, and the sticky product.

At 196 visits, add 877,296 records and 658,211,904 tape-body bytes per holder
(623,120,064 packet bytes plus 35,091,840 framing bytes). Round guard storage
only after adding the record delta to the **whole request**:
`G(R) = 33 * next_power_of_two(2 * R)` per holder. Total scratch adjustment is
`2 * (658211904 + G(R_base + 877296) - G(R_base))`; sources, fixed tape headers,
and reserve stay funded. This is a replacement delta, not a fresh topology
quote or admission result. Wavefront rounds, grouped bytes and overlapping
native scratch need actual plan construction; scratch is not a visit multiple.

After native validation is authorized, run the packet from the repository root
with a disposable `CARGO_TARGET_DIR` under `target/`:

```sh
RUST_MIN_STACK=8388608 cargo +1.85.1 test -j 1 -p pllm-garble \
  exact_energy_packet -- --nocapture --test-threads=1
```

## Frozen A50 result and pinned replacement audit

Clean `12ba7ecc`, Rust 1.85.1, `-j 1`: both Rust cases passed (56.71 s
build, 46.95 s tests). The width-896 Plan used actual masked frame exchange
and fresh test material between two local roles. All eight rows matched the
independent integer reference, including sparse acceptance, dense refusal,
square and subtree wrap aliases, the uneven tree's tail, and both sides of
the epsilon boundary. Refused rows reconstructed zero and validity false.
The 19 Python reference cases separately covered padding, feedback and
withholding both selections; native completion was not tested. Wavefront
numbers below come from schedule construction, not timed Wavefront execution.
Postflight found no matching processes, normal pressure, unchanged swapouts,
and retired disposable checkout/target. Local log:
`target/fusefss-a50-12ba7ecc.Yku9rGtU/test.log`.

| Constructed per-row quote | Checked baseline | A50 tree | Certified bypass |
| --- | ---: | ---: | ---: |
| Indexed packet bound per holder | 9,732,880 | 12,912,064 | 3,754,768 |
| Tape body bound per holder | 10,138,360 | 13,496,584 | 3,909,368 |
| Wavefront rounds | 118 | 173 | 69 |
| Grouped peer bytes per holder | 1,218,576 | 1,771,100 | 393,276 |
| Largest grouped frame | 33,428 | 33,428 | 26,644 |
| Private material across both holders | 16,473,216 | 21,485,264 | 6,567,040 |

Tree plus sticky AND has 17,349 primitive frames per holder before grouping.
The tree kernel's combined Plan/Wavefront reservation is 10,836,784 bytes;
indexed worker/dealer reservations are 3,524,486/3,470,688 bytes, and temporary
builder values reserve 28,680 bytes. Largest indexed packet bound (43,256)
and import/export overlap bounds (128,502 / 105,490) equal the baseline RMS.
These are separate reservation views, not quantities to sum into process RSS.

For a screening comparison, hold all other pinned operations fixed. There
are 24 decoder layers with two RMS sites each, one final RMS, and four
physical row visits per site (two rows in each of two selections). Replace
the old guard + RMS + sticky AND at each chosen visit by tree + sticky AND
or by certified RMS alone. Keep all final mask and release costs. Per visit,
relative to checked, the deltas are:

| Metric | Tree | Certified bypass |
| --- | ---: | ---: |
| Kernels | −1 | −2 |
| Records per holder | +4,476 | −6,272 |
| Tape-body bytes per holder | +3,358,224 | −6,228,992 |
| Wavefront rounds | +55 | −49 |
| Grouped peer bytes, both holders | +1,105,048 | −1,650,600 |
| Private material, both holders | +5,012,048 | −9,906,176 |
| Compiler work, native + 12 schedule births | +57,190,320 | −81,830,342 |

The work row applies `2 * cumulative_work + 12 * construction_work` from
`resource_quote.rs`; the precharged backing work and the residual together
give the full schedule term. Stored lookup-chunk tariff cancels for this
replacement (same RMS table and no table in guard/sticky). Public-copy
backing metadata and any changed source/lowering costs need actual
compiler entrypoint quotes. Work units are not elapsed time or source-owner
work debits.

All-tree replacement adds 877,296 records, 658,211,904 tape-body bytes per
holder, 10,780 rounds, 216,589,408 grouped peer bytes across both holders,
982,361,408 private material bytes across both, and 11,209,302,720 logical
work units. For that isolated delta to fit, the old request must be at most
8,373,345,184 cumulative peer bytes, 33,377,376,960 private material bytes,
and 263,668,604,224 work units before other changes. A fresh complete quote
must also check public copies and every admission prefix. These are thresholds
against the existing 8 GiB / 32 GiB / `2^38` cumulative caps, not a claim
that the old request's counters equal the historical disk quote.

Exact scratch replacement under fixed source layout is
`D_new = D_old + 2 * (Δtape_body + G(R_old + Δrecords) - G(R_old))`.
`D_old` includes three unchanged Q12 owners, two tape headers, both guards
and the 2 GiB reserve. Guard extent is `33 * next_power_of_two(2 * R)`:
the 4 GiB file cap allows at most `2^25` records per holder, so all-tree
needs `R_old <= 32,677,136`. On any admitted all-tree crossing, incremental
guard extent is at most 1,107,296,256 bytes per holder. Applying that bound
and the tape delta to the **historical** 35.041 GB yields a 36.36–38.57 GB
disk screen, below the ~55.86 GB free after the generated run. That does not
qualify the current scratch lease, guard tier, or exact source tariff; the
151.5 GB metadata ceiling is not the baseline. A fresh scan must derive
counts and quote max packet/body, both guards, and actual filesystem free
bytes before spawning or writing tapes.

The compiler also charges two additional Plan owners and all three cache
owners. With this packet's 271,368 bytes of retained-table plus metadata per
role, the tree kernel local peak formula gives 17,432,184 bytes versus
14,987,848 for baseline RMS (2,444,336 difference); the compiler takes a
maximum over kernels, not a sum over visits. The historical 58.89 MiB
transport quote left ~5.11 MiB under the 64 MiB cap, so this increment could
fit at unchanged metadata, frontiers, table/bridge peaks and batch windows.
It cannot settle whether a different kernel dominates, or whether real
affine bounds, a changed producer proof, or program metadata move those
peaks. Require fresh native and Python transport admission, 5 GiB launch
and 1 GiB ongoing headroom, 8 GiB sampled aggregate RSS, normal pressure,
zero additional swapouts and owner retirement. The 256 MiB oracle allowance
is a separate pre-topology charge.

The 5,400 s ordinary pinned deadline has ~2,040 s over the historical
56-minute generated extrapolation, before import/retirement and all tree
work. No width-896 end-to-end or shaped WAN time is implied by the debug row
test. At the shared 40 Mbps uplink the two added tape bodies alone represent
~263 s of dealer serialization if transferred; added peer bytes represent
~22 s per holder at 40 Mbps and the 10,780 extra dependent rounds would
cost ~431 s at 40 ms RTT if all sequential and RTT-bound. Those are separate
estimates, not additive benchmark timings. Nothing here rules out local fit;
time, whole-topology counters, and actual live memory remain qualification
blockers.

### Hybrid and smallest generated integration

Choose certified sites statically when building the separately bound program.
If `t` visits use tree and `c` use certificates, multiply the two table
columns by `t` and `c` and add once to the baseline before guard rounding.
For 49 replaced sites, `t + c = 196` with four visits per site. Seventeen
fully certified sites offset the all-tree material increase, 18 offset
tape bytes and 21 offset records; these are price break-even counts,
not certificates. Certifying only the first embedding-backed RMS would
replace four tree visits and save 42,992 records and 38,348,864 tape bytes
per holder relative to all-tree. It requires an immutable exact maximum
embedding row energy including token zero and all feedback IDs plus a
valid affine proof. Certifying later sites needs the original unclipped
producer fact for each residual predecessor over both prefixes (including
padded queries), the widened accepted output/affine proof, and revalidation
of all downstream consumers. The old guard-clipped premise is circular.
No pinned certificate count or trained fit is established.

Next source scope: extract a generated-only width-parameterized A50 row
kernel using the cached reciprocal, bind source and numeric contract, then
drive it from the existing one-layer `decoder_execution_tests.rs` fixture
under a separate generated profile. Route quote, scan, dealer and holder
construction through the same `runtime.rs` RMS row dispatch, including the
extra validity output. Reuse the existing sticky AND and final gating of
both selections. Independently verify an accepted sparse row and first- and
second-phase refusals (active, padding-token-zero, feedback), with fixed
schedule/material counts and no first-token release on a later failure.
Then reuse the existing channel harness with fresh per-request material,
one source owner per role and one tape/guard per holder: check quote/scan
equality, complete tape consumption on success, withholding and owner
retirement on failure, and wrong-profile/replay refusal. Keep legacy
profile identities and routes intact; generated tests should use nontrivial
gamma and explicitly ensure zero fallback for any supported nonzero beta.
Only after this packet passes should a pinned-profile complete native quote
and separate trained authorization be considered.

## Generated one-layer completion packet

`exact_energy_completion_owned_sources_masks_and_retirement` uses a test-only
numeric profile, one dense RoPE layer, width two, and literal 1+2. Three
independently imported Decoder-capacity sources must agree on content, layout
and work while holding disjoint files. The ordinary compiler ledger, native
resource quote, transport scan, dealer and both holder walks establish the
schedule. The test covers an accepted sparse row beyond the legacy coordinate
bound, dense active and padding refusal, late refusal through private feedback,
material replay, and a fault at holder finish. It checks both selections and
final masks, client withholding, per-holder record consumption, and terminal
transport queues on fault. This transport harness uses serialized in-memory
queues and the ordinary indexed file replay guard, not benchmark replay tapes.
All RMS rows use an independent integer oracle. Selection expectations follow
from zero generated body projections and the tied head. The test profile
cannot be selected through the SDK.

Native validation command (after slot release, from the frozen checkout, with
`CARGO_TARGET_DIR` set to a fresh disposable path):

```sh
RUST_MIN_STACK=8388608 cargo +1.85.1 test --locked --offline -j 1 \
  -p pllm-compiler exact_energy_completion_owned_sources_masks_and_retirement -- --nocapture
```

The generated Python reference suite passed (19 tests). Frozen native commit
`ef1c7a02` passed (one test, six cases, 72.91 s). It checked accepted RMS
parity and both selections; active, padding and late-feedback refusals
withheld both final outputs. Completed walks used 4,037 one-use records per
holder with three disjoint file-backed source owners. Replay and finish faults
closed and drained the transport queues without returning a client result.
The fixture reported 67 kernels, 1,088 source disk bytes per owner and
270,336 replay-guard bytes per holder. The compiler's 16,455,462-byte
reservation is a logical quote for this fixture, not observed RSS or the
batch/window peak. The fixture uses the scalar admit/transport harness.
Cleanup passed, swapouts were unchanged, and the slot was released
(`target/fusefss-ef1c7a02.wycP2dfI/validation.log`).

## Full-geometry quote-only gate

The `exact_energy_full_geometry_quote_only` test freezes the source-independent
part of the candidate quote under the separate generated exact-energy identity.
The SDK must reject that identity. For layout only the test reuses the checked
SDK preflight with public Qwen geometry: width 896, tied vocabulary 151,936,
24 layers, 49 RMS sites, two padded rows at each of two selections, active
prefixes 1 then 2. All 196 protected RMS visits are priced, including padding.
The layout yields 3,973,580,800 bytes of certified Q12 files and row statistics
per owner, or 11,920,742,400 bytes for dealer plus both holders. The native
source ingestion and compile/preparation phase bounds are separate from the
whole-request transport peak. The test prints the fixed batch plus frozen
receive charges and the remaining cap for a kernel using Wavefront receive.

Frozen `df885bd0` geometry-only validation passed (1 test, 0.14 s; 91 s clean
build). It measured the quote code, with no source open, compile/scan, or
request. The source ingestion and compile/preparation quotes were 16,708,449
and 46,134,985 bytes. Fixed batch and receive windows charged 13,341,856
bytes, leaving 53,767,008 bytes before other owners. The largest guard tier
priced 2,214,592,512 bytes per holder and refused one record beyond `2^25`.
Swapouts were unchanged; scratch, detached checkout, and Cargo target were
removed (`target/fusefss-df885bd0.JyaungXH/validation.log`).

Geometry-only reproduction, with `CARGO_TARGET_DIR` pointed at a fresh
disposable path:

```sh
RUST_MIN_STACK=8388608 cargo +1.85.1 test --locked --offline -j 1 \
  -p pllm-compiler --lib exact_energy_full_geometry_quote_only -- --nocapture
```

**Missing input for a complete quote:** a sealed, immutable full-width
public source (or a separately implemented and validated quote-only
certificate interface). `Program` still consumes recorded producer energies
and re-admits each changed RMS against actual Q12 gamma. The tree establishes
the accepted input energy ceiling, but it does not establish the output energy
after the signed-floor affine multiplication or the zero fallback. The
embedding range and maximum row energy must cover token zero and all possible
feedback IDs. Recompute the `energy.rs` ledger through the gamma and
gamma-scaled projection certificates, projection/bias bounds, RoPE,
attention, MLP, residual producers, and the final tied head. Those facts
depend on immutable coefficient values, with any needed reads on the same
bound source. Neither the legacy coordinate-clipped ledger nor identity
gamma/zero body values can stand in for the pinned source. A generated
full-width source could qualify its own bound quote only.

**Generated source-bound compile/scan gate:** `exact_energy_source_bound_compile_scan`
uses the existing fixed-file importer and real `Source`/`Program` compile
and material visitor. It consumes the compiled candidate to return public
scan counters only. Its quote binds source digest and full committed program
digest (including profile, semantic plan, ledger and schedule) plus explicit
layout; a different valid source with the same geometry cannot reuse that
binding. Generated width-2, one-layer inputs have a nonzero body, signed
weights and biases, nonunit gamma, and a possible embedding row above the
tree energy ceiling. Construction verifies the true producer bound, checks
RMS against the tree's safe energy and radius, and propagates signed affine
floors and zero fallback through the downstream ledger. The weighted
projection certificate uses the same closed reciprocal table and normalized
output bound, whose input premise here comes from the tree. The legacy
coordinate guard is never a premise for a candidate certificate. Missing
gamma and validly encoded but overflowing gamma must fail in compile. The
test owns no dealer, holder or material endpoint.

Frozen `3d1a3fd3` source-bound validation passed (1 test, 0.30 s after a
92 s clean build): one layer, width 2, vocabulary 3, initial 1 / padded 2 /
selections 2. The compile and scan kernel and record counts agreed. A
different source at the same layout failed at the scan manifest check;
missing gamma and signed-A50 gamma whose raw affine product overflows failed
in compile. No material or endpoint was created.

| Generated BatchV1 / FrozenWindow quote | Result |
| --- | ---: |
| Records / frames per holder | 4,037 / 951 |
| Largest / cumulative packet bound per holder (bytes) | 43,256 / 3,975,644 |
| Tape / replay guard per holder (bytes) | 4,137,124 / 270,336 |
| Three source owners / scratch with reserve (bytes) | 3,264 / 2,156,301,832 |
| Combined native/batch reservation (bytes) | 25,636,570 |
| Batch native / Python overlap (bytes) | 2,123,888 / 11,014,144 |
| Native / Python receive per holder (bytes) | 101,912 / 655,360 |
| Work / local compile and scan (s) | 87,450,958 / 0.092978 and 0.100832 |
| Dealer 40 Mbps tape serialization / one 40 ms RTT per frame estimates (s) | 1.654850 / 38.040000 |

Pressure stayed normal and swapouts stayed at 92,303,281. Scratch was empty,
and detached checkout, disposable Cargo target and scratch were removed.
Evidence: `target/fusefss-3d1a3fd3.fPY91rq9/validation.log`.

Frozen `0fdcd9ac` sealed-source validation **failed** (exit 101, one test,
0.23 s after an 89 s clean build). Incomplete seal refusal, source digest
and layout, phase bounds, and internal compiler/scan kernel and record
agreement passed before the work assertion: 87,449,614 sealed vs.
87,450,958 direct. Later packet, frame, guard and window assertions did not
run. Pressure stayed normal, swapouts stayed at 92,303,281, and disposable
paths were removed. Evidence:
`target/fusefss-0fdcd9ac.udNNP6DH/validation.log`.

The difference is retained owner capacity. Both paths use `TensorImport`
for tensor payloads and `RotaryCoefficients::from_f32` for the two rotary
payloads. `SourceBuilder::from_preflight` reserves exact inventory lengths;
the direct fixture grows its descriptor vectors with `collect` and `push`.
On the frozen arm64 toolchain:

| Retained descriptor backing | Direct slots | Sealed slots | Extra direct bytes |
| --- | ---: | ---: | ---: |
| Tensor (96 B: name, shape, resident-code vector, range, optional file handle) | 16 | 14 | 192 |
| Rotary (128 B: operation, theta/dimensions, two code vectors, IEEE digest) | 4 | 2 | 256 |
| **Total** | | | **448** |

Tensor inventory is one embedding, three RMS gammas, seven projection
weights and three biases; the tied head adds no tensor. Both paths charge
the same populated names, shapes, values/file owners and rotary payloads.
`Source` charges vector capacity in resident bytes, so Program metadata
differs by 448 B. `Quote::bootstrap` charges three metadata owners to
schedule work and three source reservations to public-copy bytes; all
kernel/cache charges use the same bound graph and source contents. The work
delta is therefore `3 * (192 + 256) = 1,344`. Transport `aggregate_base`
also charges three metadata owners, deriving a sealed peak of
`25,636,570 - 1,344 = 25,635,226` B. This is schedule-owner accounting;
`SourcePhaseAdmission` separately bounds ingestion/compile ownership in
bytes. Neither path's schedule work measures IEEE decode, digest or seal
work. No producer debit changes.

Next **corrected generated sealed-source terminal** command, with `CARGO_TARGET_DIR` and `TMPDIR`
pointed at fresh disposable paths after the native slot is free:

```sh
RUST_MIN_STACK=8388608 /usr/bin/timeout 600s cargo +1.85.1 test --locked --offline -j 1 \
  -p pllm-compiler --lib exact_energy_sealed_source_quote_terminal -- --nocapture
```

This packet exercises `SourceBuilder::append`, `append_rotary`, consuming
`seal_source`, and the existing `compile_ownership` gate before deliberately
entering the test-only candidate compile/scan. It rejects incomplete input
at seal, compares the direct and sealed plan/source/profile bindings, and
derives the permitted work, copy and peak differences from the direct
fixture's spare descriptor slots. It retains the packet/frame/guard/window
assertions. The terminal returns scalar prices and digests, without a
program, transport admission, or executable SDK descriptor.
Frozen `7d9a3f06` native validation passed (1 test, 0.38 s; clean build
90 s): direct/sealed work 87,450,958 / 87,449,614, tensor/rotary slack
192 / 256 bytes, sealed peak 25,635,226 bytes, 4,037 records and 951 frames
per holder. Incomplete seal, separately bounded ingestion, and scalar
packet/frame/guard/window assertions passed.
`target/fusefss-7d9a3f06.rndlYjnU/validation.log` retained. The zsh
cleanup trap could not resolve `find` or `tee`; manual postflight confirmed
removal of disposable worktree, Cargo target and scratch, normal pressure,
unchanged swapouts and slot release. Use absolute utility paths in a future
restricted-PATH wrapper. Disk
numbers above are the Decoder v2
external-AAD formula from `MaterialTape.price` applied to actual scan counts,
plus two guards, three source owners and the free-space reserve. The native
scan peak already includes native receive and native/Python batch. It prints
Python receive separately and does not claim a process/RSS price. Quote
compile and scan time are local wall time for this fixture. Tape serialization
and serialized round latency are separate estimates, not request elapsed time.

**Pinned full-width packet is blocked:** an inactive descriptor-backed
single-shard reader now exists, but lacks a funded exact-pin caller and a
native adapter into this private terminal.
`runtime/source_io.py::_read_range` opens the path for each frame and
compares `lstat`/`stat`/`fstat` identity; its source lock hashes a separate
open. This is not a digest and import on the same retained descriptor.
`fusefss_qwen_oracle.py` hashes and parses on one descriptor but consumes
private prefixes and is not the bounded source importer. The Python native
`describe_tensor` terminal cannot select the candidate and cannot run its
transport scan. Do not repurpose either command as the candidate quote.

The generated bridge reuses `_AuthenticatedSourceFile` (the dormant
source-generation owner), `checkpoint_shards.parse_shards` and the source
lock's regular-file identity and SHA-256 contract. BumbleBee exact-descriptor
staging demonstrates the logical/physical descriptor join and uses the same
shard parser; its separate `file_digest` pass and timestamp checks do not
authenticate bytes read later. Here, one bounded descriptor pass commits the
whole-file digest and the digest of each 64 KiB leaf from the same read
buffers. Later header and weight reads verify every touched leaf before
constructing an immutable `bytes` frame. The builder consumes that frame
synchronously. Path replacement cannot retarget the descriptor; in-place
mutation cannot substitute a different frame unless it defeats SHA-256.
Identity/truncation checks are additional refusals, not proof of
immutability or of path stability after the last observation. Mutation of
already-verified bytes cannot change frames already appended. Any observed
mismatch or read/append failure prevents the terminal and cancels the builder.

Size-only reader pricing: for file size `S`, leaf size `L=65536`,
effective header limit `H=min(header_limit,max(0,S-8))`, and `T` tensors,
reserve `ceil(S/L)+1` seal reads requesting `S+1` bytes, followed by at
most `C=1+ceil(H/L)+floor(S/L)+T` logical range calls (at most `2C`
positioned reads and `2CL` requested bytes). SHA-256 input is bounded by
`2S+2CL` (whole pass, leaf table construction and reauthentication).
The leaf table retains `32*ceil(S/L)` bytes. Reserve the maximum of the
reader seal peak, its range peak plus `H`, and table plus `2H` for header
assembly. The parser releases the 8-byte prefix after length validation
and before the header read; the maximum-header regression checks this
lifetime directly. At the 4 GiB file and 4 MiB header ceilings the bridge payload
bound is 10 MiB; this excludes JSON objects, inventory/control, page
cache, native source work/ownership and config/tokenizer/rotary phases.
These bounds price I/O and hash work; they do not measure time or RSS.

Generated reader and source-owner regressions passed (51 tests). Command
(no native execution):

```sh
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider \
  tests/test_authenticated_safetensors.py tests/test_authenticated_source_file.py
```

The generated join is an ignored compiler unit test plus a private Python
fixture producer. It makes its own reverse-layout, one-layer F32 shard,
pins the generated bytes, and sends authenticated frames over an inherited
pipe with ordinal, element offset and length. Native order, exact shape
extent and dtype come from `SourceBuilder` inventory and the fixed generated
F32 contract. Native checks the frame tag and exact length before append,
then requires a terminal marker, pipe EOF and successful child exit.
The marker can only follow reader close and final identity verification.
The test reuses existing rotary fixture bytes and consumes the builder into
`seal_source` and the existing checked-A50 scalar compile/scan. It checks
scalar parity and fd retirement on success, and defines digest refusal,
post-first-append truncation, order rejection and authenticated NaN append
failure. Fault paths drop the draft and reap the child before returning.

Reader and pipe raw payload price is 128 KiB + 32 bytes: 48 KiB + 32 for
reader buffers on the 16 KiB file/header ceiling, 32 KiB per pipe stream
and Python buffer envelope, and 16 KiB for a Rust frame. The test charges
that above `SourcePhaseAdmission.ingestion_peak_bound`, with the
compile/prepare reservation checked separately after the reader retires.
This is a generated payload budget. Python interpreter/JSON metadata,
page cache and native temporary files still require host and disk preflight.
The compiler test does not issue Python `_funded_source_qualification`
leases; the pinned path still needs that lifetime around both owners.

Next **generated descriptor bridge** command, on a frozen checkout with
fresh disposable `CARGO_TARGET_DIR` and `TMPDIR`. Point
`PLLM_GENERATED_BRIDGE_PYTHON` at an absolute Python interpreter with
repository dependencies installed (including NumPy); the test sets
`PYTHONPATH` to the frozen checkout. Use the ordinary supervised slot and
preflight after the active job releases it.

```sh
RUST_MIN_STACK=8388608 /usr/bin/timeout 600s cargo +1.85.1 test --locked --offline -j 1 \
  -p pllm-compiler --lib exact_energy_generated_descriptor_bridge -- --ignored --nocapture
```

Lightweight checks: 51 Python reader/owner tests, four generated producer
smoke cases (ordered success, digest refusal, late truncation and malformed
offset), scoped Ruff, rustfmt and diff checks.

Frozen `07e3e6a5` passed the native generated bridge once: 0.76 seconds
for the test after a 90-second clean debug build. It checked direct scalar
parity (4,037 records, 951 frames), pre-append digest refusal, late
truncation, malformed frame offset, authenticated nonfinite native append
refusal, and no quote on failure. Child wait and before/after descriptor
counts checked retirement. Scratch was empty; pressure, swapouts, and
provider inventory were unchanged. The log is
`target/fusefss-07e3e6a5.NZUTBhHq/validation.log`. The 11,788,877-byte
ingestion bound, 131,104-byte reader/pipe bound, and 25,635,226-byte scan
reservation are quotes for this fixture; no RSS measurement or pinned
checkpoint read was made.

The next **generated exact-lock selection** packet exercises
`runtime/_fss_qualification_lock.py` with a local synthetic Hub snapshot,
the shared canonical lock, and the real retained Python reader. No cache
or native run is required:

```sh
.venv/bin/python -m pytest -q tests/test_authenticated_safetensors.py \
  tests/test_authenticated_source_file.py \
  crates/pllm-compiler/tests/fixtures/fss_decoder/test_exact_energy_reference.py
```

Selection bounds inventory and metadata before reads, hashes the exact
config bytes to hand to the parser, and streams tokenizer and other
lockable metadata in 64 KiB slices. The tokenizer is never instantiated.
It resolves the logical weight link via the shared cache containment rule
and binds the SHA-256 ETag and observed size as declarations under both
independent canonical pins. Selection does not open the weight. The
retained descriptor must verify the whole weight against that hash before
native append. The generated test distinguishes these steps with a
same-length corrupted blob under the unchanged ETag; it also verifies
that a late logical-link replacement prevents finishing the draft.
SHA-1-only, direct-file (no ETag), indexed, and multi-shard weights refuse
at selection. Trusted cache ancestors remain a requirement.

Selection and the pre-finish recheck apply the canonical SourceLock
membership predicate within the same bounded directory walk. A canonical
member outside the decoder envelope (such as an extra `.txt`, `.model`,
`.tiktoken`, or `vocab.*` file) refuses before stat or payload reads for that
entry. Recognized members remain subject to the existing envelope and pin
checks. Non-members such as `README.md` and `.gitattributes` still count
toward the traversal cap but are not read. Generated late-addition checks
verify descriptor close and draft cancellation before seal or quote.

The reader quote now explicitly separates pre-builder header payload
from the append overlap: during append, leaf-table bytes plus at most two
64 KiB payload windows, before parser/control backing, pipe charges,
monitoring, and the native ingestion owner. This is a logical payload
bound, not allocator or RSS evidence. The private selection record exposes
the exact pins required by `_funded_source_qualification`; it is not a
funded caller or public result.

The generated private receipt adapter in `exact_energy_quote_adapter_tests.rs`
checks the ingestion/reader overlap and compile-prepare bound before input
copy. It holds the existing 64 MiB native cap as a conservative allowance
until an actual scan price is available, then reports the actual scan price.
It charges external owners independently and checks source backing plus the
2 GiB scratch reserve before copy. The supplied numbers are lease amounts and
free-space observations from a future supervisor; the adapter itself does not
acquire either. It checks cooperative cancellation at seal, compile, scan and
receipt handoffs; the existing compiler work and allocation limits still
apply inside those phases. It consumes the draft, serializes a closed scalar
schema into fixed staging, and copies at most 4 KiB into the caller's private
result buffer. Seal refusal or cancellation, including after a complete scan,
leaves that buffer empty. No Program, material or role handle can escape.

**Generated private receipt adapter validation (`b782ac48`).** The command
below passed once in a clean detached checkout with fresh disposable Cargo
and scratch directories: 1 passed, 3,252 filtered out, 0.42 s test time
after a 90 s clean build.

```sh
RUST_MIN_STACK=8388608 /usr/bin/timeout 600s cargo +1.85.1 test --locked --offline -j 1 \
  -p pllm-compiler --lib exact_energy_generated_quote_adapter -- --nocapture
```

The test rejected funding one byte below the aggregate phase allowance and
scratch one byte below source backing plus reserve, both before append.
Incomplete seal, immediate cancellation, and cancellation after scan and
serialization all left the fixed output buffer zeroed. The success case
consumed the draft and returned a scalar receipt shorter than 4 KiB, with
zeroed tail, `execution_admitted: false`, 4,037 records and 951 frames per
holder, and a 25,635,226-byte quoted scan peak. The phase and disk arguments
were synthetic. The test did not launch a reader, hold monitored leases, or
measure importer RSS. Launch checks found 11,336,859,648 bytes available
memory, 52,285,400 KiB available disk, normal pressure, and no competing
native command. The ten baseline provider PIDs and the swapout counter
(92,303,281) were unchanged at postflight; scratch was empty before removal.
Verified removal of the detached checkout, Cargo target and scratch, then
released the slot. Local log: `target/fusefss-b782ac48.sIRJbEye/validation.log`.

The independently reviewed canonical membership fix (`09091305`) closes
the omission at both selection and pre-seal recheck. The generated late
addition case reaches append, then refuses before seal and retires the
descriptor and draft. This tests the lock and reader contract independently
of the native receipt and resource scope.

The monitored process boundary between exact-lock selection and this
adapter is now validated for generated inputs (below). The adapter is
test-only; existing PyO3 `seal`
methods return program owners, bypass the candidate-only scalar contract,
and cannot be used here. A private offline consumer must accept the selected
config bytes and authenticated shard, verify native weight layout/dtype and
rotary inventories, run within actual live leases, and accept the terminal
marker only after reader close and child wait. Put into scope the process
running *both* import and candidate scan; starting `ExecutionResourceScope`
inside the existing Python reader would omit its native parent. Start the
scope before pin reads and retain it through backing and child retirement;
publish the private receipt only after successful scope finish. Keep the
cooperative checks and an external process deadline. No checkpoint-bearing
command is authorized by this packet.

**Supervised join blocker.** `ExecutionResourceScope.launch` adopts a direct
child before returning, but `communicate` and `_LaunchEpisode._drain` use
`Popen.communicate` and can collect unbounded stdout and stderr before the
caller can reject the output. Slicing the returned bytes does not enforce
the result limit, including during failure cleanup. A direct bounded
`_OwnedPipe.read` is blocking I/O with no scope deadline or drain
acknowledgement. The generated descriptor bridge also spawns its Python
reader inside Rust; periodic descendant discovery does not establish
custody before that child reads, or guarantee discovery of a short-lived
reader. Move both child launches under the supervisor rather than relying
on discovery or treating a terminal marker as a child wait.

`ExecutionResourceScope.launch(..., result_limit=4096)` now opts a direct child
into a separate bounded stdout path with stdin and stderr disabled. The
collector checks one overflow byte, requires exit status zero and owned
process retirement, and rechecks resources and deadline before returning
private staged bytes. Bounded output is closed without draining on teardown.
The caller still must retire non-process owners and pass the final scope
decision before publishing. Keep tool/test output off that channel.

The existing memory and disk ledgers can fund the join; scalar arguments to
`fund` remain checks, not lease handles. `_funded_source_qualification`
resolves before funding and starts its watchdog after that, so it does not
provide the needed outer supervision. Reuse its admission-rooted
`reserve_cleanup_slot` pattern to hold both actual ledger contexts and the
scratch owner, acquire conservative generated bounds before lock selection
under the active scope, and release only after affirmative process and
scratch retirement. In particular, an ordinary disk context exits and
refunds even when the body raises; `finally: exit_stack.close()` after an
uncertain `scope.retire()` would release backing capacity without custody
proof. Final scope telemetry and the deadline must still pass before the
private result leaves the supervisor.

Required generated controls for the joined packet: lease refusal before
copy, late lock/frame refusal, lost or oversized result, and final telemetry
or deadline refusal after a valid result is staged. Verify both child waits
and scratch retirement, plus retained leases on uncertain cleanup. The
standalone adapter command above does not exercise this join; use the
generated supervision selector below for those checks.

Review requirements for the remaining bridge:

1. Reuse the exact local revision and config/checkpoint/source-lock pins in
   `runtime/fss_benchmark_audit.py`. Bound config (16 KiB), file count, weight
   file length and Safetensors header using the existing source inventory
   limits. Hash raw config and parse those same bytes; hash weights and read
   the header and all requested ranges on the same retained regular-file
   descriptor. Check identity before and after both passes. Validate tensor
   names, layouts, shapes, dtype and ranges against the native inventory;
   feed at most `import::MAX_FRAME_BYTES` (64 KiB) per ordered append. Use
   the existing rotary procedure, padded rows zero and one, and seal only
   after all pin and identity checks. Verify the original source-lock
   membership and hashes, including its tokenizer entry; no tokenizer
   instance or private prefix is needed to derive all-vocabulary facts.
2. Fund one immutable source owner through retirement using the existing
   `_funded_source_qualification` lifetime and `SourcePhaseAdmission`.
   At pinned geometry the source-only native scratch floor is
   3,973,580,800 + 2 GiB = 6,121,064,448 bytes. The geometry-only
   ingest/compile quotes above exclude external reader/monitor owners; for
   the loaded source use `compile_ownership` and its actual phase and
   retained-owner bounds. Install `ExecutionResourceScope` before the first
   pin read (the funded lifetime's watchdog starts after resolve); keep
   5 GiB launch / 1 GiB ongoing, 8 GiB aggregate RSS, normal pressure and no
   swapout growth through cleanup. Use an external 600 s source-quote
   command deadline plus cooperative cancellation at frame/phase boundaries.
   Do not apply a 4 KiB process-wide `RLIMIT_FSIZE` to the importer: that
   would also cap legitimate source backing writes. Bound the separate
   result channel to 4 KiB and emit only closed stage/reason or public price
   scalars after retirement.
3. Require width 896, vocab 151,936, 24 layers and 49 RMS sites across
   both two-row selections (196 total visits). Run fresh candidate compile
   with the Decoder work ceiling `2^38`, then `BatchV1`/`FrozenWindow` scan,
   preserving the first refusal and its public stage. The tree's admissible
   energy and actual gamma are rechecked at every site, including final RMS,
   with subsequent affine/projection and producer facts derived by the
   existing source-bound ledger. On a complete scan pass counts and window
   reservations to `price_transport`; partial counters cannot price a
   complete tape. No checkpoint-bearing command is frozen until that
   bridge is implemented, reviewed, and separately authorized. Full-width
   facts, scan totals, process peak and trained deadline remain unpriced.

* **Disk:** price each Decoder v2 tape with `MaterialTape.price` (maximum
  packet, cumulative packet bytes and single whole-request record count; 40
  bytes of framing per record). Add both full indexed guards and the source
  cost above, plus 2 GiB free-space reserve. Before any tape/guard the exact
  source-plus-reserve floor is 14,068,226,048 bytes. With the current 32 GiB
  tape cap and actual last guard tier (2,214,592,512 bytes/holder at up to
  `2^25` records), the cap envelope is 87,216,887,808 bytes; it cannot establish
  fit or refusal. The all-tree substitution delta above is exact for the
  isolated row kernels. Apply it to the whole-request count before rounding,
  and reprice changed non-RMS kernels rather than assuming their counts.
  Compare the complete quote to fresh free space on native `TMPDIR`; the
  older 35.041 GB and 151.5 GB quotes do not establish fit.
* **Peak:** use the scan's maximum live kernel bound: two worker owners,
  dealer export, 16 frame-copy slots, Wavefront extra, and two native frozen
  receive windows where used (8 records / 64 KiB each). Add three program
  metadata and cache owners, two live-array owners, fixed admission slack,
  and native plus Python batch-v1 overlap as in `transport_diagnostics.rs`.
  Check the resulting 64 MiB combined cap; do not add batch or native receive
  twice. Price Python receive/tape bridge and process owners using the
  existing topology estimator; a static reservation cannot qualify 8 GiB
  sampled aggregate RSS, 5 GiB launch / 1 GiB ongoing headroom or zero swapouts.
* **Time:** the 5,400 s deadline leaves 2,040 s against the historical
  ~3,360 s local generated estimate, before import/retirement and the new
  work. The isolated tree delta alone gives ~263 s of serialization if both
  tape bodies cross the dealer's shared 40 Mbps uplink, and a ~431 s
  latency estimate for 10,780 extra serialized rounds at 40 ms RTT. These
  are independent estimates. Use full scan counters and an ordinary timed
  run (100/40 Mbps per party for WAN comparisons) to qualify elapsed time;
  neither logical work units nor the generated debug test measures it.

### Generated supervision packet and native child boundary

`supervised_quote.py` is a fixture-only supervisor. It starts
`ExecutionResourceScope` before lock selection, takes a cleanup slot, and
charges 256 MiB of incremental memory and 1 MiB of scratch with a 2 GiB
free-space reserve. Scope adopts both children before exact-lock selection
and releases neither input until then. The authenticated reader writes an
ordered, F32-only frame file capped at 32 KiB; its successful exit and the
lock recheck gate native input staging. The reader has no output pipe, so
the scope-wide bounded collector runs only on the final quote. The scratch
transfer is a private,
atomically renamed local file with a 16 KiB config cap. Deadline and policy
checks surround the filesystem calls; they are not kernel I/O deadlines.
The scalar receipt is capped at 4 KiB. Late lock, child-exit, cancellation,
schema, overflow, cleanup, or final telemetry failure withholds the receipt.
Unconfirmed scratch retirement retains the cleanup slot and both charges.

```sh
.venv/bin/python -m pytest -q tests/test_fss_supervised_quote.py
```

The lightweight packet uses actual child processes, authenticated descriptor
reads and real ledger reservation objects, with mocked capacity/telemetry
observations and a Python stand-in that exercises the same descriptor
redirection as the native child. It does not validate native draft custody,
rotary binding, or measured RSS.

The ignored native child uses the existing consuming `fund`/`quote_only`
adapter. It receives the config pin separately from the post-adoption
packet containing little-endian u32 config length, exact config, ordered
`<u32 ordinal, u32 element offset, u32 byte length>` F32 frames, then `done`
and EOF. It verifies the digest, exact generated configuration, same-device
scratch and funding, derives native shapes independently, and appends the
generated rotary fixture through the builder. The quoted layout is
`(1,2,2,3)`. The child checks that packet and native backing descriptors
have retired before sending a receipt. A POSIX launch shim preserves the
scope-owned result pipe on fd 3 and redirects libtest stdout elsewhere
before `exec`, keeping one tracked PID and a raw receipt on the result pipe.
The child and launcher are test-only.

Run once from a frozen checkout with a fresh disposable `CARGO_TARGET_DIR`
and `TMPDIR`, live 5 GiB launch / 1 GiB ongoing headroom, 8 GiB aggregate
RSS cap, zero swap growth and free scratch exceeding the 2 GiB reserve.
Build the wheel from that same clean frozen checkout using the standard
uv/Maturin workflow in `CONTRIBUTING.md`. Use a fresh packet directory and
separate disposable Cargo targets for the wheel and the selected test.
The fixture scripts and Rust test come from the checkout; the supervisor
and reader import PLLM from the wheel installed in the same isolated venv.
Run the blocks in order in one shell; stop on any failed command.

```sh
set -eu
mkdir -p target
packet=$(mktemp -d "$PWD/target/fusefss-supervised.XXXXXXXX")
export UV_PROJECT_ENVIRONMENT="$packet/build-env"
uv sync --locked --offline --python 3.13 --no-install-project --no-install-package torch
UV_PROJECT_ENVIRONMENT="$packet/runtime" \
  uv sync --locked --offline --python 3.13 --no-dev --no-install-project
export PLLM_GENERATED_BRIDGE_PYTHON="$packet/runtime/bin/python"
RUSTUP_TOOLCHAIN=1.85.1 CARGO_TARGET_DIR="$packet/wheel-cargo" \
  uv run --offline --no-sync maturin build --release --locked --offline -j 1 \
  --interpreter "$packet/build-env/bin/python" --out "$packet/wheels"
uv pip install --offline --no-deps --python "$PLLM_GENERATED_BRIDGE_PYTHON" \
  "$packet"/wheels/*.whl
```

Torch is a development dependency and is not used by the generated quote.
Sync both environments before building. Project sync keeps the locked
registry provenance that the exported-requirements install lost in the
previous offline attempt.

Before Cargo, confirm the frozen commit and clean tracked state, establish
exclusive slot and pressure/swap/disk baselines, and run this origin and
live telemetry preflight. The venv must contain the single wheel built
above, with no editable install. The launchers ignore `PYTHONPATH` and
user site packages while keeping their own fixture directory importable.

```sh
fixture="$PWD/crates/pllm-compiler/tests/fixtures/fss_decoder"
verifier="$fixture/verify_quote_wheel.py"
verify_wheel() (
  environment=$1
  shift
  test -s "$verifier" || exit 1
  output=$("$environment/bin/python" -EsB "$verifier" "$fixture" "$environment" \
    "$packet"/wheels/*.whl "$@") || exit 1
  printf '%s\n' "$output"
  printf '%s\n' "$output" | grep -Fxq "Verified wheel origins: $environment"
)
verify_wheel "$packet/runtime" --darwin-telemetry
```

Invoke the verifier directly from the frozen checkout; do not source
extracted Markdown or process-substitution output. Require exit zero and
the final `Verified wheel origins:` line for the requested environment
in the log.

The `843437c4` attempt stopped at Python import preflight before Cargo.
`b69f8f98` fixed clean source imports; the installed runtime still provides
the real `pllm._native.macos_host_memory()` required by the Darwin memory
lease. The sample above checks that dependency; the supervised scope
still enforces its own availability, pressure, RSS, swap, and deadline
checks throughout the selected test.

```sh
mkdir "$packet/scratch"
CARGO_TARGET_DIR="$packet/test-cargo" TMPDIR="$packet/scratch" RUST_MIN_STACK=8388608 \
  /usr/bin/timeout 600s cargo +1.85.1 test --locked --offline -j 1 \
  -p pllm-compiler --lib exact_energy_generated_supervised_quote -- --ignored --nocapture
```

After postflight and retirement checks, clean both disposable Cargo targets
and remove the packet's temporary wheel, venvs and scratch.

**Installed-wheel validation.** The command above passed on clean detached
`73fa33c5cba24cd195d5e6e210a6c7e0d7afd21c` with the locked runtime sync
correction `a5d1cff3`. Both offline Python 3.13.15 syncs passed before build
(105 Torch-free build packages, 66 runtime dependencies, including
`annotated-doc==0.0.5`). The release wheel built in 2m39s and installed
without resolving dependencies. Distribution provenance and installed
Python/native paths passed preflight. The actual Darwin sample reported
10,741,841,920 available bytes and normal pressure. Before Cargo, the host
gate observed 12,309,839,872 available bytes and 51,793,457,152 free disk
bytes. Cargo Rust 1.85.1 was locked/offline with `-j 1` and a 600 s external
timeout; the clean test build took 1m29s and the single selector passed in
3.07 s (3,254 filtered out).

The width-2, one-layer, generated 1+2 success returned a receipt shorter
than 4 KiB with `execution_admitted: false`, 4,037 records and 951 frames
per holder, and 25,635,226 bytes quoted scan peak. Five classified faults
withheld the receipt: locked config digest (41), wrong rotary theta (42),
wrong frame ordinal (43), trailing terminal bytes (43), and an
authenticated NaN rejected on append (44). Reader exit precedes packet
delivery; the native child's descriptor count returned to baseline, and
the supervisor completed child retirement, scratch removal and final
policy checks. Postflight found empty scratch, normal pressure, unchanged
provider inventory and 92,303,281 swapouts before and after. Disposable
checkout, wheel, venvs and both targets were removed; the slot was
released. Local log:
`target/fusefss-73fa33c5-sync.vi9JCL3O/validation.log`.

This is live supervision of a small generated import and scan. The log
does not report a measured aggregate RSS peak; it cannot qualify pinned
source import, full-width producer bounds, transport fit or trained time.

### Pinned offline weight transfer prerequisite

The generated transfer assumes F32, one frame per tensor, at most 64
tensors, a 16 KiB weight file, a 32 KiB packet, and a fixture rotary
table. It reads the entire stream back into Python and stages a second
disk copy. Neither that lifetime nor the 256 MiB / 1 MiB lease pair can
be carried over as a full-width price. The pinned native layout has
width 896, 151,936 tied vocabulary entries, 24 layers, and separate
rotary inventories; the physical tensors require exact checkpoint
dtype, shape and orientation, not a Python F32 conversion. A dtype
allowed by `SourceBuilder` is not proof that it is the expected pinned
dtype. Keep the config and tokenizer pins and the one-unindexed-shard
rule in `_fss_qualification_lock`; no fixture helper resolves that pin.

`qualification_frames.py` freezes the reusable weight-transfer contract
for a single private spool. Reuse the retained descriptor and verified
leaf reader; the writer never holds a tensor or the full stream. Frame
headers independently bind ordinal, dtype tag, offset in source
elements, and length. Exact membership and sizes come from an admitted
physical inventory supplied to both ends. Expected chunks are at most
64 KiB even if the whole transfer exceeds u32. The logical disk charge
is payload + 17 bytes per frame + 4 bytes for the terminal. The spool
write and one sequential read each cost that many bytes (plus the
consumer's one-byte EOF probe). Each side hashes the exact spool once;
the reader's digest must travel through a separate bounded custody
handoff, and the consumer must match it before seal. This binds spool
payloads as well as frame headers. Retained-descriptor hash/read work and
header/append payload peaks come separately from `_import_bound`. These
are pre-copy bounds, not actual allocator usage or a lease.

The smallest next join is a test/benchmark-only native consumer of
this single spool. Under an active scope and leases, independently
derive and bind physical inventory/dtypes and rotary semantics from
the pinned config and native layout before releasing the authenticated
reader. Verify actual spool extent, device and exclusive private
ownership; after successful reader exit and lock recheck, open once
and read bounded frames directly into the funded native builder.
Consume ordered F32 cosine/sine windows via the existing `_rotary_specs`
and `_rotary_frames` procedure and `append_rotary`, checking IDs, shapes,
theta and extents against the native admitted plan. Use one spool lease
overlapping native source backing (3,973,580,800 bytes quoted at pinned
geometry), metadata and disk reserve. Price reader header/control and
spool buffers plus the waiting native child at reader peak; price
native append buffers, backing and phase owners after reader retirement.
Do not count projected sequential owner retirement as actual custody.
Add native source and scan work under the existing `2^38` cap; the
Python spool models I/O bytes, not native work units. Reuse consuming
`seal_source`/candidate compile and scan, close the spool and retire
native backing before bounded stdout, then retire both children and
scratch and pass final scope checks before delivering any scalar result.

### Generated supervised native streaming packet

The private libtest child now derives sorted physical shapes and layouts
from `SourceBuilder::admitted()` and joins them with a closed fixture dtype
policy (BF16 vectors, F32 matrices). The independently authenticated
reader checks those exact dtypes against the generated shard header. The
child also checks its ordered rotary IDs, extents, theta and operation
attributes against the admitted plan before opening the spool. It
generates bounded F32 windows using the host-libm formula and reuses
`append_rotary`. The success assertion compares the final source digest
with the original fixture's canonical Q12 tensors and F32 rotary bytes.

The reader writes one private `0600` spool and stages a separate 32-byte
digest after close. Only after successful reader exit and exact-lock
recheck does the supervisor transfer that digest and locked config to
the child. The reader and supervisor never build a whole-stream buffer
on this path. The native child checks exact spool length, scratch device,
single link, private mode, and descriptor identity in the scope-created
private directory. It reads bounded headers plus one reusable at-most
64 KiB payload, hashes the exact bytes it appends, and checks terminal,
EOF, digest and final descriptor identity before closing and sealing.
Data appended before a late digest refusal stays private; the draft
drops without sealing or returning a receipt. This custody protocol
assumes trusted processes inside the private scratch directory.

The scope holds the existing 256 MiB memory lease and 1 MiB scratch
lease plus 2 GiB free-space reserve before selecting the generated lock.
The native funding check charges 2 MiB alongside native ingestion for
the reader/stream buffers and separately retains 128 MiB for external
owners. The reader's quoted raw peak must fit 1 MiB; the rotary append
pair is bounded to 64 KiB combined. The disk check includes one spool
(`payload + 17*frames + 4`), 64 KiB for control files and filesystem slack,
and 1,088 logical bytes of native source backing at fixture geometry.
The native check deducts spool and control charges before funding backing
and reserve; neither lease is refunded while either child or scratch may
still be live. These figures are bounds, not measured RSS or allocated
disk blocks. Successful output is a ≤4 KiB scalar receipt after native
backing retirement; the scope publishes only after both children and
scratch retire and final telemetry passes.

The opt-in packet defines expected success (4,037 records, 951 frames,
25,635,226-byte scan reservation) and fail-closed controls for config
digest (41), rotary (42), authenticated NaN append (44), same-length late
payload corruption (45), late file truncation (46) and dtype mismatch
(47). Buffered and streaming append refusals share exit 44. The launcher
counts a classified refusal only after successful lease and cleanup-slot
drain, scope release, clean resource and retirement acknowledgements
within the terminal deadline, the expected child status, and empty
scratch. A drain failure surfaces with the original child refusal as
its cause, even if process-scope release succeeded. The separate native
continuation control checks a 64 KiB frame plus a short BF16 tail and
refusal on tail truncation after the first append.

Native build and validation are pending. Full width still needs an
independently pinned per-tensor dtype/physical layout contract
(`source_shapes` carries shapes, not dtypes), a funded exact-lock caller
that exchanges that contract before allowing transfer, and pinned
rotary-head geometry parity against `_rotary_frames`. The native quote terminal
rejects resolved ownership and non-fixture vocabulary/layout, and the
supervisor intentionally admits only the synthetic source, 16 KiB shard
and 32 KiB spool. The full-width path needs its own reviewed private
terminal binding, bounded control inventory, and actual overlapping disk,
allocation and native `2^38` work pricing including source-derived
producer bounds and scan. No checkpoint target or command is enabled.

On clean `6e139d3e`, the standalone post-scratch lease-close regression
passed. The full source-only selection stopped during collection because
`test_benchmark_timeouts.py` imports `pllm._native`.

For streaming qualification, first run both locked syncs and build and
install the same-frozen-commit release wheel as above. Install that exact
wheel into the locked Torch-free build environment as well. Verify its
wheel provenance and package/native origins there using `verify_wheel`.
Run the scoped tests from the frozen checkout with
pytest's checkout `pythonpath` disabled. Explicit source-only subprocess
fixtures retain their own import paths.

```sh
uv pip install --offline --no-deps --python "$packet/build-env/bin/python" \
  "$packet"/wheels/*.whl
verify_wheel "$packet/build-env"
```

After verifying build environment origins:

```sh
/usr/bin/timeout 60s "$packet/build-env/bin/python" -EsB -m pytest -o pythonpath= \
  -q tests/test_authenticated_safetensors.py \
  tests/test_authenticated_source_file.py tests/test_fss_supervised_quote.py \
  tests/test_fss_qualification_plan.py \
  tests/test_bounded_owned_result.py tests/test_benchmark_resource_policy.py \
  tests/test_benchmark_timeouts.py \
  crates/pllm-compiler/tests/fixtures/fss_decoder/test_exact_energy_reference.py
```

Only after the suite passes, verify the isolated runtime origins and
actual Darwin `host_memory` sample with
`verify_wheel "$packet/runtime" --darwin-telemetry`.
Recheck exclusivity, memory, disk, pressure and swap before the build,
scoped suite, and native selector. Use the runtime-only Python for Cargo:

```sh
mkdir "$packet/scratch"
CARGO_TARGET_DIR="$packet/test-cargo" TMPDIR="$packet/scratch" RUST_MIN_STACK=8388608 \
  /usr/bin/timeout 600s cargo +1.85.1 test --locked --offline -j 1 \
  -p pllm-compiler --lib exact_energy_generated_streaming_quote -- --ignored --nocapture
```

The clean `6e139d3ecdf7ce7164f1ba2515c7256302fb3f96` run with command
correction `b7b39181` passed 369 installed-wheel tests and the streaming
selector (1 passed, 3.49 s). Log:
`target/fusefss-6e139d3e-wheel.XoYbchpY/validation.log`.
The selector qualified seven arms with retirement: mixed BF16/F32 and
rotary success; config digest, rotary, authenticated-NaN append, late
corruption, truncation, and dtype refusals. Success quoted 402 spool bytes,
14 source frames, 2,100,034 reader hash bytes, a 4,347-byte reader bridge
peak, 1,088 native backing bytes, 87,449,614 work units, a 25,635,226-byte
scan peak, and 4,037 records and 951 scan frames per holder.

The installed Darwin runtime sampled **10,909,614,080** available bytes
out of **34,359,738,368** physical bytes with normal pressure.
Pre-Cargo gate: **12,179,030,016** available bytes and **52,496,486,400**
free disk bytes. Swapouts stayed at **92,303,281**; pressure stayed normal,
provider inventory was unchanged, scratch was empty, disposable paths
were removed, and the slot was released. The quoted peaks are allocation
bounds, not measured RSS.

### Pinned-geometry private prerequisite

`qualification_plan.py` reconciles a separately pinned physical manifest
(exact lock/config/tokenizer/checkpoint IDs, dtype, storage shape and
orientation, and rotary digests) with native preflight metadata. It prices
descriptor hash and read work, the 64 KiB framed spool, simultaneous
reader/native ingestion and backing, compile/scan allowance, control
overhead and scratch. The private launcher owns both children and both
leases before selecting the exact lock. The reader cannot begin copying
until the native child independently matches inventory, checks rotary
bytes and confirms funding. Reader exit and exact-lock recheck precede the
digest handoff; bounded receipt publication follows backing/child/lease
retirement and final telemetry. The 5 GiB / 1 GiB / 8 GiB / zero-additional-
swap guards remain in force.

`tests/test_fss_qualification_plan.py` uses generated metadata only. The
synthetic all-BF16 inventory has 290 tensors, 988,065,536 payload bytes
and 48 rotary tables of shape `[2, 64]`; these are fixture inputs, not
verified checkpoint metadata. The Python regression waits for the reader
to watch `reader.json`, checks the actual manifest-pin argument in the
quote child, and requires exit 48. It verifies that only `quote.packet`
was published, the reader never received input, both children retired,
and both leases were returned. The scoped checkpoint-free lightweight
suite passed 380 tests in the development environment; this does not
replace the installed-wheel gate above.

For the pinned metadata-only packet, use the same offline same-source
wheel build/install, origin checks, scoped `-EsB -m pytest -o pythonpath=`
suite, and Darwin and host gates above. After creating the disposable
scratch directory, run this non-ignored selector in place of the streaming
selector:

```sh
CARGO_TARGET_DIR="$packet/test-cargo" TMPDIR="$packet/scratch" RUST_MIN_STACK=8388608 \
  /usr/bin/timeout 600s cargo +1.85.1 test --locked --offline -j 1 \
  -p pllm-compiler --lib \
  fss_decoder::transport::tests::exact_energy_completion::quote_adapter::supervised::exact_energy_pinned_geometry_metadata_only \
  -- --exact --nocapture
```

**Observed native result (`e2b2f216`).** The exact non-ignored selector
passed in 0.17 s (1 passed, 3,256 filtered out; clean build 1m35s).
It checked the generated 290-entry inventory digest, 48 rotary tables,
and manifest-pin, square-tensor orientation, and rotary-digest refusals.
The isolated runtime printed the installed package/native origins and
sampled 10,912,940,032 available bytes with normal Darwin pressure.
Pre-Cargo: 12,326,600,704 available memory bytes, 52,305,190,912 free disk
bytes. Swapouts stayed at 92,303,281, pressure stayed normal, provider and
party inventory was unchanged, scratch was empty, disposable paths were
removed, and the slot was released. Log:
`target/fusefss-e2b2f216-metadata.N87zRN8O/validation.log`.

**Scoped Python result and provenance gap (`e2b2f216`).** The log records
both offline installs from the same wheel path, and 380 tests passed in
12.06 s, including the classified-refusal and lease checks above.
The command used the absolute fresh build interpreter, `-EsB` (ignores
Python environment variables and user site; suppresses bytecode writes),
and `-o pythonpath=` (disables the repository's `python` path injection).
`tests/test_benchmark_timeouts.py` imports `_native` at collection; the
clean checkout has only its `.pyi`, and no suite conftest injects a
replacement. These support installed-wheel imports, but the build-env
origin check produced no evidence: `sed` had no input-file argument,
and sourcing its empty output succeeded. The runtime origin check ran
separately. The earlier `6e139d3e` streaming log has the same build-env
provenance gap; its native result and runtime preflight stand.

Smallest remaining gate: on a clean checkout of the frozen test source,
install the exact same-source wheel into the locked Torch-free
environment and run the corrected build-env verifier, then the same
scoped pytest command if qualifying the Python pass under that explicit
gate. For `e2b2f216`, take the verifier from this runbook revision but point
its fixture argument at the frozen `e2b2f216` checkout. The prior archive
and venv were retired; if no matching artifact
is available, rebuild only the same-source wheel. No Cargo selector
rerun is needed for Python provenance.

**Inputs still needed for an authenticated full-width quote.** Reuse the
offline `Qwen/Qwen2.5-0.5B-Instruct` revision
`7ae557604adf67be50417f59c2c2f167def9a775` and the four SHA-256 values in
`fss_benchmark_audit.SNAPSHOT_PINS` (config, tokenizer, checkpoint, and
SourceLock). Under the scope and pre-copy reservations, `_select_pinned_lock`
requires exact canonical membership, one unindexed Safetensors member,
and its declared SHA-256 and exact extent bound by the pinned lock. The
declaration does not authenticate the blob's content.

- Supply a separately reviewed, bounded physical-manifest byte string and
  its SHA-256 pin: those four lock pins, exact shard extent, every tensor
  name with exact storage shape, layout/orientation and dtype, and the
  SHA-256 of the cosine/sine F32 windows for each rotary ID. Do not promote
  the synthetic all-BF16 list or synthetic shard size to a real pin.
- Bind independently derived native metadata to the exact config and the
  checked ring50 Q12 profile at `(1, 2, 896, 151936)`, decoder capacity,
  sequence bound 2. Check names, shapes, orientation, rotary ID/shape/theta
  and host-vs-native coefficient digests (48 `[2, 64]` tables, theta
  1,000,000 at generated geometry). Authenticate native ingestion peak,
  source backing extent, compile/prepare peak and scan allocation bounds
  before releasing the reader, with the `2^38` work cap unchanged.
- Reuse the retained descriptor to hash the full blob and verify header
  and leaf reads on that descriptor against the lock and manifest.
  Budget descriptor hash/preads, spool frames, native backing, overlap,
  scratch and reserve before copying. Recheck lock membership/identity
  and match the private spool digest before consuming seal.
- After seal, derive actual quantized range/energy certificates
  (including affine gamma and downstream producers) from the source.
  Price the candidate compile/scan work and peak, material records,
  frames, tapes/replay guards and transport windows at full geometry.
  Bind a private full-width quote terminal that retires source backing
  before receipt release and keeps the existing scope through final
  telemetry. Metadata parity alone establishes neither source-derived
  compile/scan fit nor live RSS or deadline fit.

#### Authenticated metadata-only prerequisite (generated definition)

`QualificationPlan.bind_metadata` checks the reviewed physical manifest
against the native inventory and host rotary digests, and independently
compares native backing, ingestion, compile/prepare, scan cap and work
limit against reviewed expected totals. For a real packet, obtain physical
shape and dtype expectations from authenticated publisher metadata or an
independent reviewed inventory for the exact revision. Bind the exact
manifest bytes and SHA-256 outside the attempted read. Bind the native
totals and metadata-child peak bound to the exact config, profile and
frozen executable in that same reviewed packet; a child may confirm these
values, never supply its own expected values. The generated test inputs
and the completed native geometry proof above do not supply real pins.

For the later private caller, use the reviewed metadata price and grants
before any lock selection or blob open. Start `ExecutionResourceScope`,
hold cleanup ownership plus memory and disk leases (including the
existing 2 GiB free-space reserve), and adopt the metadata children before
releasing their inputs. Debit the bounded exact-lock observations
separately: up to 32 MiB of non-shard metadata in the selected inventory,
including a config capped at 16 KiB, plus resolver and membership/identity
passes. These operations are outside the descriptor counters. Carry
the private lock/config and the manifest pin to the native metadata
preflight (`preflight_source_with_capacity`, without constructing a funded
draft). Require its acknowledgement on a scope-owned handoff only
after inventory, rotary, and totals match; an exit failure, unexpected
acknowledgement, or deadline withholds reader input. Use the same offline
`_select_pinned_lock` contract; revision, membership and four parent pins
must match, with no resolver or network fallback.

`fund_metadata` checks logical hash/pread bytes and calls, memory and disk
grants. The reader peak reserves 16 MiB for verified header overlap,
plus a separately bounded native metadata child, 256 MiB for external
owners and 1 MiB of control overhead. This phase budgets 1 MiB logical
disk for control, with no weight spool or native backing. Its descriptor
quote includes the full SHA-256 pass, leaf-table hashes, the EOF probe,
and at most two checked leaves for each prefix/header request; it has
no tensor-range or append charge. “Metadata-only” still reads the whole
file to verify the independently locked digest. It does not decode or
transfer tensor values. `_verify_shard_metadata` reuses the same retained
descriptor for that pass and verified header parsing, and closes it
before returning. `verify_metadata` rechecks the lock before and after;
only an aggregate price is staged.

For publication, the private supervisor must confirm both child exits,
descriptor and control scratch retirement, lease/cleanup drain and final
scope telemetry within the terminal deadline. Emit only aggregate
counts/bounds (tensor and rotary counts, hash/pread bytes and calls,
memory and disk) under the existing 4 KiB receipt cap with
`execution_admitted: false`; no source paths, offsets, names or digests.
The generated-only `supervise_generated_metadata` caller uses the same
scope, children, leases and terminal handoff as the generated streaming
quote. It charges the lock's logical reads, hashes and membership walks
before lookup, separately from the retained reader's header/hash price.
The exact lock opens config, resolver and streamed metadata nonblocking
and checks regular-file descriptor identity before reading, including for
permitted Hugging Face cache symlinks.
The quote role receives the locked config, reviewed manifest and independent
manifest pin. Its `quote.ack` must be atomic, at most 4 KiB, and exactly match
the canonical acknowledgement (manifest, inventory and rotary digests and
five reviewed native totals) before `reader.json` is created. The reader
exits without writing frames. The quote role must exit successfully before
the supervisor releases the reader, even after a valid acknowledgement. The
quote role's bounded stdout must match the same acknowledgement. Only after
retirement and final resource handoff does the caller construct the aggregate
result.

Frozen checkpoint-free command from repository root:

```sh
.venv/bin/python -m pytest -q tests/test_authenticated_safetensors.py -k supervised_metadata_packet
```

The lightweight suite retains an owned subprocess double and fixture telemetry
to test caller faults, including a correct acknowledgement followed by a failed
child exit, FIFO swaps at config, resolver and tokenizer opens, and valid direct
resolver and cache-linked metadata.

#### Generated native acknowledgement validation

The private Rust child replaces the double in the native validation packet. It
reads one bounded, nonblocking, no-follow regular-file descriptor on the leased
scratch device. It matches the locked config and exact manifest bytes to their
pins, checks canonical manifest encoding, derives the 1+2 semantic inventory
and rotary coefficients, and compares all five recomputed native totals to the
parent's separate pins. The generated fixture pins the two phase bounds from
native preflight of its frozen config before staging any packet, fixes backing,
allocation and work limits separately, and hashes rotary bytes with the Python
host reference. This exercises binding to pinned totals; it does not provide an
independent implementation of the phase-pricing arithmetic. No draft or spool
is created. The same canonical acknowledgement (strictly under 4 KiB) goes to
the inherited result descriptor and the atomic private marker.

For one validation attempt, use a clean detached checkout of the commit that
contains this packet. Take the exclusive validation window, use disposable
checkout, build/runtime environments, Cargo targets, wheel and scratch, and
record provider/party inventory, available memory, pressure, swap-used bytes,
swapouts and free scratch before starting. Use the two locked offline syncs
above (skip Torch in the build environment), then run the documented standard
same-source `uv run --offline --no-sync maturin build --release --locked --offline
-j 1` with Rust 1.85.1 and a 600-second external timeout. Install that single
wheel offline with `--no-deps` into both environments. Require the corrected
`verify_wheel "$packet/build-env"` success line before running the exact scoped
`-EsB -m pytest -o pythonpath=` suite above. Require the isolated
`verify_wheel "$packet/runtime" --darwin-telemetry` success line and real Darwin
sample before Cargo. Recheck exclusive ownership and resource baselines before
build, pytest and Cargo. Keep the 5 GiB launch / 1 GiB ongoing headroom, 8 GiB
aggregate RSS, normal pressure, zero swap growth and 2 GiB scratch reserve.
Run only:

```sh
mkdir "$packet/scratch"
PLLM_GENERATED_BRIDGE_PYTHON="$packet/runtime/bin/python" \
CARGO_TARGET_DIR="$packet/test-cargo" TMPDIR="$packet/scratch" RUST_MIN_STACK=8388608 \
  /usr/bin/timeout 600s cargo +1.85.1 test --locked --offline -j 1 \
  -p pllm-compiler --lib \
  fss_decoder::transport::tests::exact_energy_completion::quote_adapter::supervised::metadata::exact_energy_generated_metadata_ack \
  -- --exact --ignored --nocapture
```

Require the generated success and all classified refusals (config, manifest,
packet envelope and encoding, FIFO/symlink, physical orientation/dtype, rotary
and total substitutions). Each arm requires its exact gate-specific exit status;
generic I/O, inventory or rotary failures cannot qualify. The wrong-earlier-gate
control repeats the orientation substitution with a wrong manifest pin and
requires the launcher to reject the manifest refusal as orientation evidence.
All refusals, including this control, must withhold reader input and publication
and retire both children, scratch and leases with successful terminal resource
handoff.
Confirm empty scratch, unchanged swap counters and provider/party inventory,
and normal pressure on postflight; remove disposable paths before releasing the
exclusive window.

**Observed generated qualification (`691a9fb4`).** One exclusive attempt
from clean `691a9fb413d9fdc86d54c81f63c97ba3bb6aa86e` built the locked offline
release wheel with Rust 1.85.1 and installed it into both locked environments.
`Verified wheel origins` appeared for `build-env` before pytest and for
`runtime` before Cargo. The installed runtime's live `macos_host_memory()`
sample reported 11,238,064,128 available bytes, normal pressure, and
`macos_mach_dispatch_v2`. Log:
`target/fusefss-691a9fb4-ack.H5e06ai3/validation.log`.

The installed-wheel suite used the build interpreter with
`-EsB -m pytest -o pythonpath= -q` and a 60-second external timeout.
All 401 tests passed in 16.94 s. Exact file selection (last file passed
by absolute path in the detached checkout):

```text
tests/test_authenticated_safetensors.py
tests/test_authenticated_source_file.py
tests/test_fss_supervised_quote.py
tests/test_fss_qualification_plan.py
tests/test_bounded_owned_result.py
tests/test_benchmark_resource_policy.py
tests/test_benchmark_timeouts.py
crates/pllm-compiler/tests/fixtures/fss_decoder/test_exact_energy_reference.py
```

The exact `metadata::exact_energy_generated_metadata_ack` selector above
passed (1 passed, 3,258 filtered out, 1.56 s; clean test build 1m29s).
Success matched the bounded acknowledgement and returned aggregate
metadata for 14 tensors and two rotary tables with `execution_admitted: false`.
The fixture checked all ten classified refusals: config digest
(41), rotary digest (42), packet envelope (46), manifest pin (48), native
totals (50), FIFO (52), symlink (53), noncanonical manifest (54), orientation
(55), and dtype (56). The wrong-earlier-gate control returned 48 and was
rejected as evidence for 55 after clean retirement. Refusals withheld the
reader input and result; both children retired, scratch emptied, and
resource ownership returned to baseline.

The monitored Cargo command including compilation peaked at
4,635,443,200 bytes sampled aggregate RSS, with 10,775,805,952 minimum
available bytes. The separate wheel build and scoped pytest peaks were
2,638,233,600 and 275,169,280 bytes. Pressure stayed normal through
postflight, sampled swap use and swapouts stayed at 2,294,087,680 bytes
and 92,303,281 pages, provider/party inventory was unchanged, scratch was
empty, disposable paths were removed, and the slot was released. These
are generated-packet observations, including compiler processes where
stated; they do not bound a pinned metadata child's RSS.

#### Independent inputs for a later real metadata-only packet

| Input | Recorded evidence and remaining work |
| --- | --- |
| Exact revision, file membership, and four parent digests | The reviewed `tests/fixtures/qwen25_checkpoint_files.json` records the seven canonical file rows, including the 659-byte config and tokenizer SHA-256. `fss_benchmark_audit.SNAPSHOT_PINS` already records all four parent digests for this revision. Independently reconstruct the aggregate checkpoint and SourceLock digests from the sorted recorded rows and the exact Hugging Face repo/revision/commit using `_lock_rows`' domain-separated canonical encoding. Match the committed digests before any lookup; the supervised caller still has to verify real membership and identity. For no-weight preflight, use raw config bytes from the reviewed exact-revision publisher artifact and verify their SHA-256; the reformatted test config carries geometry, not those pinned bytes. |
| Raw shard extent and header identity | The exact-revision publisher tree recorded in `paper/TEN-METHOD-COVERAGE.md` supplies the LFS SHA-256 and **988,097,824-byte** extent, also present in the seven-file fixture. This SHA-256 identifies the shard, distinct from the aggregate checkpoint digest. The completed GKM source audit in `docs/research/gkm-checkpoint-bounds.md` records a **32,280-byte** header (excluding the 8-byte prefix) and SHA-256 `bd808652be103f0e4e29786b9aa8829e0f38607880486926c7246ee2de577a76`; the remaining 988,065,536 bytes are tensor payload. These are independent extent and header-identity expectations. |
| Canonical physical manifest and SHA-256 | Native geometry gives the expected 290 semantic names, shapes and layouts, including `[151936, 896]` tied embedding in `rows_features`. The recorded publisher tree and header digest do not supply the full per-tensor rows. Obtain those rows from authenticated publisher header metadata or an independently reviewed inventory bound to the above header/shard; otherwise use a separate retained-descriptor attestation. Join observed names, storage shapes and dtypes with reviewed semantic layout rules (especially orientation of square matrices, which shape cannot distinguish). Neither config `torch_dtype` nor matching total bytes resolves per-tensor dtype. Freeze and review canonical manifest bytes and their SHA-256 before the attempted reader can observe the source. |
| Rotary digests | Source-independent: the public config geometry and the checked 1+2 semantic plan determine 48 rotary IDs, `[2, 64]` windows, theta 1,000,000 and split-half pairing. The independent Python host F32 reference (`fss_source._rotary_specs` / `_rotary_frames`) can produce SHA-256 over little-endian cosine bytes followed by sine bytes for each ID without a weight read. The `e2b2f216` geometry test already compared the reference's common digest (`0d057add69453c97e0cd97aa293ecdfbdc80db10dca05913190d4ec656254bf3`) to native results. Bind the actual host ID-to-digest map to the hash-verified exact config before freezing the real manifest; the host libm encoding is not a portable exact-real specification. The generated acknowledgement fixture's theta 10,000 is not the pinned contract. |
| Native acknowledgement totals and metadata-child bound | Source-independent given exact config, checked profile, decoder capacity and frozen build. Static limits are 64 MiB scan allocation and `2^38` work. The `df885bd0` geometry run supplies prior quote values: 3,973,580,800 bytes native backing per owner, 16,708,449 bytes ingestion peak, 46,134,985 bytes compile/prepare peak. Native backing is not raw shard extent or metadata scratch. Re-derive/review those three exact values from `preflight_source_with_capacity` in a separate no-weight preflight bound to the intended executable and exact config. Independently bound that executable's metadata-child peak (including packet read/parse, inventory, rotary and acknowledgement) and price reader/owner overlap; the generated 64 MiB child allowance and compile-inclusive RSS do not establish that bound. |

**First attestation step:** reconstruct the parent lock from recorded rows
and seek a reviewed copy of the full bounded header or inventory tied to the
recorded header SHA-256. With header bytes, compare extent and digest and
extract names, storage shapes and dtypes, then cross-check the independent
semantic layouts; no checkpoint access is needed for that route. If only the
digest is available, separately authorize one supervised, read-only,
retained-descriptor pass against the exact lock: authenticate the complete
file by the pre-pinned LFS SHA-256, verify the bounded prefix/header on
that descriptor and match the recorded header digest. Retire ownership before
releasing private metadata for review. Do not decode values or let the later
qualification attempt set its own expected pins.

##### Frozen publisher-header attestation definition (checkpoint-free controls)

`tests/test_checkpoint_pin.py::test_recorded_exact_revision_lock_matches_loader_contract`
reconstructs the sorted seven-row lock for `Qwen/Qwen2.5-0.5B-Instruct` at
`7ae557604adf67be50417f59c2c2f167def9a775` (both revision and commit).
Independent canonical JSON and domain-separated hashes match `_lock_rows`
without a resolver or filesystem observation. The checkpoint digest is
`f69322057253c4fb853c10e73da5d84111262e0fb1edba33933b9e5b8caf59fd`,
and the SourceLock digest is
`383f5ed6947ba56ceed6083a9503d6302f09559e1e57ee614409900b36084c29`.
The config and tokenizer rows match the two remaining parent pins. This
verifies commitments over the records; it does not reauthenticate cache files.

No authenticated raw header or complete reviewed tensor inventory was found
in the retained repository evidence or existing target receipts examined.
The GKM source audit records the 290-tensor census, exact header extent and
digest; `docs/evidence/research-conditional-weight-codec.json` corroborates the
header digest and publisher SHA-256 expectation but explicitly did not
rehash the whole shard in that run. Neither supplies the complete physical
rows. The prior GKM `report.json` and `finalization.json` were not retained
in the inspected target tree.

If a reviewed authenticated header is still unavailable, the later offline
CPU-only attestation has one selected file and one read attempt:

1. Start an `ExecutionResourceScope` and fund exact-lock selection, descriptor
   work, reader runtime, parser objects, bounded result transfer and overlapping
   supervisor ownership before source lookup. Keep existing pressure,
   headroom, swap, deadline and custody checks. The only permissible source
   is `_select_pinned_lock` with the four reviewed pins. Recheck logical
   membership and bind the selected `model.safetensors` row to publisher
   size **988,097,824** and SHA-256
   `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`.
2. Use `_attest_shard_header` in the owned reader with the fixed **32,280**
   byte header, recorded digest and **290** tensors. The shared nonblocking,
   identity-checked owner hashes the entire file in 64 KiB leaves and checks
   EOF; only then does it re-read the prefix and header via leaf verification
   on that descriptor. Compare the independent header digest before parsing.
   Check dtype/shape syntax, exact count and coverage without gaps, overlap
   or trailing bytes. The payload passes through the bounded hash buffer
   only: no tensor-range reads, decoding, spool, source builder, native
   child, ingest or scan.
3. Price the phases separately. The existing `LOCK_PRICE` covers exact-lock
   read/hash and directory-entry ceilings. From `_header_attestation_bound`,
   shard authentication and header checks reserve at most **15,083** positioned
   calls, **988,359,969** requested bytes (including EOF and leaf re-reads),
   **1,976,490,072** SHA-256 input bytes (whole file, leaf hashes and header),
   and **964,992** bytes of bridge payload with zero append payload. These
   conservative logical ceilings exclude interpreter, descriptor/control
   objects, parsed rows, result buffering and OS work; charge those separately
   under the existing aggregate policy. Do not fund a payload scratch file.
4. Recheck lock membership/identity after the reader closes the descriptor.
   Stage only sorted `(name, storage shape, dtype)` rows in a private bounded
   result (64 KiB encoded cap; refuse overflow). No paths, offsets, payload,
   raw header or manifest pin leave the reader. Use bounded owned-child result
   capture; release the private metadata to reviewers only after verified
   success, child/descriptor and scratch retirement, lease return and final
   resource handoff. The public result is limited to aggregate evidence:
   recorded identities, row count, priced work and monitored retirement.
   Any refusal, cancellation or uncertain retirement withholds both outputs.

Generated `test_header_attestation_*` controls cover mixed-dtype success,
header-only reads after full authentication, independent publisher/header
pin refusals, wrong extent/count, invalid coverage, mutation, truncation,
replacement, cancellation and unconfirmed close. They exercise the descriptor
primitive, not the future real supervisor or its resource bounds. A later
review must join authenticated storage metadata to trusted semantic
orientation (particularly square matrices), freeze the independently derived
rotary map and canonical manifest, and bind native totals and the
metadata-child peak to the exact executable. The attestation cannot issue
the expected manifest, operate a quote child or qualify those later gates.

##### Private CPU-only publisher-header launcher (frozen, real cache unrun)

`attest_publisher_header.py` joins the seven-file membership and four recorded
parent pins to the retained-descriptor primitive. Before lookup it requires
the separate lock and shard work ceilings, **270,055,808 bytes** for overlapping
supervisor/reader runtimes, parser, descriptor and bounded controls/results,
and **128 KiB** for scratch and a staged result on the same device, with the
existing **2 GiB** disk reserve. These are
admission charges; live aggregate RSS, headroom, pressure, swap and the
monotonic **120 s** deadline still apply. The owned reader gets a private
control file only after selection agrees with the pins. Its output is capped
at 64 KiB. The supervisor stages it in a mode-0600 sibling and flushes and
`fsync`s it under the lease. It publishes with a no-replace hard link only
after reader exit, lock recheck, scratch/lease retirement and a fresh monitored
handoff. An occupied destination stays intact.
Generated coverage is in `tests/test_fss_publisher_header.py`.

Later, from a clean checkout of this packet and an exact same-source offline
wheel already installed in a private Python 3.13 runtime, verify provenance
and live Darwin telemetry as below. Only after separate authorization for the
real cache read, invoke once with the trusted offline cache and private,
pre-created empty scratch and reviewer directories (`RUNTIME`, `WHEEL`,
`SCRATCH`, and `REVIEW` are absolute paths; reviewer directory mode 0700, owned
by the invoking user and on the scratch device). Set `WHEEL_SHA256` to the
recorded SHA-256 of the exact wheel produced by the clean frozen build.
Verifier, supervisor and reader use the same `-IB` launcher, verify the exact
wheel digest and installation origin, and check imported PLLM module origins
and hashes against that wheel's `RECORD` before loading them.
The native package supplies only the existing Darwin telemetry; the reader
does no native model work. Use a trusted checkout and Python environment.

```sh
set -eu
umask 077
F="$PWD/crates/pllm-compiler/tests/fixtures/fss_decoder"
"$RUNTIME/bin/python" -IB "$F/run_publisher_header.py" \
  --verify "$RUNTIME" "$WHEEL" "$WHEEL_SHA256"
HF_HUB_OFFLINE=1 "$RUNTIME/bin/python" -IB "$F/run_publisher_header.py" \
  --pinned "$RUNTIME" "$WHEEL" "$WHEEL_SHA256" "$SCRATCH" "$REVIEW/storage.json"
```

`storage.json` is private reviewer output. Use the pinned command's exit
status as the result:

| Exit | Disposition |
| --- | --- |
| **0** | Complete output committed, staging sibling removed, and aggregate success log written and flushed. |
| **1** | Pre-commit refusal. No new destination; any existing destination is unchanged. |
| **74** | Complete output committed; staging cleanup failed. Treat cleanup as incomplete. Reconcile only the private `.storage.json.*.tmp` sibling after confirming it is a hard link to `storage.json`. |
| **75** | Complete output committed and staging sibling removed; success-log write or flush failed. The log may be incomplete or absent. |

Post-commit diagnostics are best effort; a broken stderr cannot replace exit
74 or 75. Keep `storage.json` intact on either exit. An unexpected process
status does not establish whether publication completed. Do not retry, report
or commit the rows. Confirm scratch emptiness before accepting a clean result.

##### Authenticated inventory and full-width quote slot

The isolated offline CPU-only header run at `281e4180` passed in 2.11 s.
Same-source wheel SHA-256:
`89e675b6bdb28605efdd5c53555f08a713346f532065a2b15dac3a4772e03046`.
The four parent pins, publisher shard SHA-256, 32,280-byte header SHA-256 and
290-row count matched. Pressure was normal before and after, swap and swapouts
did not increase, and the reader, scratch and disposable build retired.

`run_pinned_quote.py` consumes the existing private reviewer output in memory.
The independently constructed Qwen2 tensor contract agrees with all 290
authenticated shapes and dtypes; it fixes oriented projections as `[out, in]`,
including square Q/O. The frozen layout digest also matches the earlier
checkpoint-free Rust geometry fixture. Two positions, split-half width 64 and
theta 1,000,000 produce the independently pinned coefficient digest, bound to
48 reviewed graph labels. The canonical manifest matches the independently
derived manifest pin. Native totals below remain **expected** from `df885bd0`
until the new executable agrees; the historical attestation cannot establish
the exact-config native totals or the native child peak.

| Charge | Expected before the new slot |
| --- | ---: |
| Metadata hash / positioned request bytes / positioned calls | 1,984,715,328 / 996,617,505 / 15,209 |
| Metadata aggregate memory / scratch excluding reserve | 386,924,544 / 1,048,576 bytes |
| Scalar aggregate memory / scratch excluding reserve | 336,592,896 / 4,962,954,064 bytes |
| Scalar backing per owner / raw spool | 3,973,580,800 / 988,324,688 bytes |
| Three request source owners / with 2 GiB reserve | 11,920,742,400 / 14,068,226,048 bytes |
| Request disk cap envelope including max tapes and replay guards | 87,216,887,808 bytes |

The metadata memory charge budgets an estimated 96 MiB for the child, covering
the 64 MiB native phase ceiling plus 32 MiB for executable/runtime and packet,
parse and acknowledgement owners. It is a planned charge, not measured RSS.
The 386,924,544-byte reservation adds 256 MiB external, 16 MiB reader overlap
and 1 MiB control. It is an incremental host ledger charge, not the enforced
RSS ceiling. The live policy separately enforces 5 GiB launch and 1 GiB ongoing
free-plus-inactive floors, an 8 GiB sampled aggregate RSS ceiling for controller
and owned processes, and zero swap growth. It does not enforce the estimate as
a budget for process residency.

The waiting Python reader can overlap Rust preflight. The reader receives its
first source control only after the valid native acknowledgement, native exit
zero and a fresh lock recheck; the shard hash and native preflight therefore
do not overlap. The checkpoint-free full-width synthetic supervisor test
observed this ordering, telemetry, zero exits and lease/scratch retirement.
A local source-Python startup probe (inert `_native` stub, generated rows,
one RSS reading per process, no real lock or wheel verifier) sampled 72,892,416
bytes for the controller and 59,670,528 bytes for the waiting reader.
Their 132,562,944-byte sum plus the estimated native, reader and control
charges yields 251,052,032 bytes, 135,872,512 below the reservation. This
supports keeping the estimate for planning; exact-wheel verifier/import RSS,
native test executable residency, and occupied reader RSS remain unmeasured.
The reservation is therefore plausible but not a proven bound on concurrent
residency.
The scalar gate repeats exact native totals before publishing reader readiness.
A complete receipt is compared to original work, material, frame, public-copy
and 64 MiB live-scan limits. Tape and guard use full-request records and maxima:
external-AAD tape pricing and whole-request indexed rounding. Actual full-width
tape, replay and disk fit are unobserved. Quote resources belong to the
qualification-only generated exact-energy program (`execution_admitted=false`).
The ordinary checked-energy profile
`fusefss.dense-rope-checked-energy-ring50-q12.v1` needs its own plan and binding.

The `b2a307ac` packet stopped at the geometry test
(`target/fss-metadata-b2a307ac.xa0kN30j/geometry.log`): ingestion and
compile/prepare were 16,708,841 and 46,136,161 bytes. No checkpoint was
opened and no native acknowledgement or metadata RSS sample was produced.
The fixture used quoted `"0.000001"` where the pinned config has numeric
`1e-06`, lowered as `"1e-6"`. The ledger charges each RMSNorm's retained
epsilon string: `(2 × 24 + 1)` sites per graph, two graphs, four extra
bytes per site, or 392 extra plan bytes. Ingestion charges one plan and
compile/prepare charges three, so the two deltas are 392 and 1,176 bytes.
The corrected geometry test binds the checked-in config to the publisher
config digest and checks both representations. The exact totals, admission
limits and table above remain unchanged: the 64 MiB scan allowance still
dominates the scalar phase overlap, and no tape counts were measured.

After independent review and a fresh exclusive slot, use a frozen clean
checkout, an exact installed same-source release wheel and its digest, and
a test executable from an ordinary locked single-job Cargo build of the
same source. Require the checkpoint-free exact-config geometry and
representation assertions to pass and verify the installed wheel before
the gated metadata command:

```sh
RUST_MIN_STACK=8388608 cargo +1.85.1 test --offline --locked -j 1 \
  -p pllm-compiler --lib exact_energy_pinned_geometry_metadata_only -- --nocapture
"$RUNTIME/bin/python" -IB "$F/run_publisher_header.py" \
  --verify "$RUNTIME" "$WHEEL" "$WHEEL_SHA256"
HF_HUB_OFFLINE=1 /usr/bin/time -lp "$RUNTIME/bin/python" -IB "$F/run_pinned_quote.py" \
  --metadata "$RUNTIME" "$WHEEL" "$WHEEL_SHA256" \
  "$REVIEW/storage.json" "$SCRATCH" "$TEST_EXE" "$TEST_EXE_SHA256"
```

`F` is the frozen checkout's `crates/pllm-compiler/tests/fixtures/fss_decoder`;
`SCRATCH` is an empty mode-0700 directory on the admitted device. Bind the test
executable from the same Cargo invocation and capture its digest. Use ordinary
offline uv/Maturin with one job and a disposable target, then recheck disk,
pressure, available memory, aggregate RSS and swapouts before the metadata
command. That command reauthenticates the shard without decoding or copying
tensor payloads. Its bounded native and reader handoffs are private and retired
by the existing admission scope; no new reviewer output is published.
Record wall time and the redacted receipt's `sampled_peak_aggregate_rss_bytes`,
`minimum_available_bytes`, `maximum_swap_used_growth_bytes`, and
`maximum_swapout_growth_bytes`; recheck pressure and swapouts after retirement.
Compare the sampled aggregate with the reservation separately from the policy
ceiling. An over-reservation sample invalidates the estimate even if metadata
verification succeeds. Neither the 100 ms scope samples nor `time -lp`
establish a simultaneous process-lifetime peak bound.
The separate `--scalar` command needs review of metadata success and its own
real-source authorization.

##### Observed pinned metadata pass (`0872a492`)

Clean `0872a492f66a9b37a63d255dae29e4b830f89d01` passed same-source installed
wheel verification and the exact-config Rust geometry control (1/1;
`target/fss-metadata-0872a492.qUF9ojxb/geometry.log`). Wheel SHA-256:
`b3b96693b54ba2c55918da57d777b34e5e3e501b46823c6b9ee4d734f87a3e28`.
The offline metadata run took 2.26 s. The private marker and fd-3 both
matched the canonical 460-byte ACK, SHA-256
`cb3719890c9e39a6fddf0466cb384a53f9f066b1f2c14cb5bb2ba21075bc1646`.
Only the ACK digest and aggregate receipt are recorded here.

| Receipt / resource observation | Result |
| --- | --- |
| Verified inventory | 290 tensors, 48 rotary tables |
| Native backing / ingestion / compile-prepare bounds | 3,973,580,800 / 16,708,449 / 46,134,985 B |
| Scan / work caps | 67,108,864 B / 274,877,906,944 units |
| Shard hash / positioned request / calls (quoted) | 1,984,715,328 B / 996,617,505 B / 15,209 |
| Separate lock hash / read / entries (quoted) | 34,078,720 B / 33,620,032 B / 390 |
| Memory / scratch reservation (scratch excludes reserve) | 386,924,544 / 1,048,576 B |
| Sampled aggregate RSS / minimum available memory | 169,492,480 / 10,165,747,712 B |
| Swap-used growth / swapout growth | 0 B / 0 pages |

Pressure stayed normal. Both children, scratch and leases retired; the
disposable checkout, wheel, environment and Cargo targets were removed before
slot release. The shard body passed through authentication buffers; no weights
were decoded or imported. `execution_admitted: false`. The sampled metadata RSS
does not measure scalar import, compile or scan residency.

##### Next scalar packet: checkpoint-free gate first

The parser follow-up to `0d854e6a` is frozen at `af286029`. Require its
independent review before choosing the packet commit. Once BumbleBee releases
the exclusive native slot, build a same-source wheel and verify its installed
origins on the frozen checkout as above. Run these checkpoint-free controls before any new shard
access. The Python tests exercise the bounded terminal and retirement with
generated children; the exact Rust controls exercise real compile and scan
refusal producers. Keep the ordinary locked, offline, single-job build and use
disposable scratch and Cargo targets.

```sh
/usr/bin/timeout 60s "$packet/build-env/bin/python" -EsB -m pytest -o pythonpath= \
  -q tests/test_fss_supervised_quote.py tests/test_fss_qualification_plan.py \
  tests/test_fss_publisher_header.py
prefix=fss_decoder::transport::tests::exact_energy_completion::quote_adapter
for test in exact_energy_generated_quote_adapter \
    exact_energy_generated_scalar_scan_refusal_keeps_rejecting_bound \
    supervised::exact_energy_pinned_geometry_metadata_only; do
  CARGO_TARGET_DIR="$packet/test-cargo" TMPDIR="$packet/scratch" RUST_MIN_STACK=8388608 \
    /usr/bin/timeout 600s cargo +1.85.1 test --locked --offline -j 1 \
    -p pllm-compiler --lib "$prefix::$test" -- --exact --nocapture || exit 1
done
```

Require one Rust pass per selector. The adapter's invalid gamma must append
and seal before refusing `compile/domain`, with no scan timing. The scan
control compiles the valid source and walks its schedule before refusing
`scan/aggregate_reservation/resource`, with observed bytes above the original
64 MiB limit. The adapter also cancels after scan at receipt handoff, leaving no
success bytes. Require Python wrong-stage, compile/scan refusal, timeout and
retirement/resource veto controls to pass; import, binding, and premature
child failure cannot substitute for the intended refusal. The exact-config
geometry selector must reproduce the five ACK totals on the new executable.
This does not require repeating the pinned metadata read.

##### One full-width diagnostic attempt, after the checkpoint-free gate

Require separate real-source authorization and a fresh host preflight after the
controls. Use the existing `--scalar` launcher with the same operand layout as
`--metadata` above, independently recorded digests of the **new** same-source
wheel and libtest executable, and the retained private reviewer input. Rebind
the reviewed revision, four parent pins, publisher shard, manifest, layout,
dtype, rotary and all five native totals; the earlier ACK is evidence for these
expectations, never a credential or a live descriptor. Check the scalar
336,592,896 B memory and 4,962,954,064 B scratch charges plus the 2 GiB free
reserve (7,110,437,712 B free on the scratch device). Keep 5 GiB launch /
1 GiB ongoing headroom, normal pressure, 8 GiB sampled aggregate RSS and zero
swap growth through retirement. The existing 600 s scalar scope covers the
real read, import, compile, scan and retirement. Do not retry on a stop.

1. **Pre-copy gate.** Under the scope and both leases, native checks locked
   config, Decoder geometry, exact totals, manifest inventory/rotary and funding
   before `quote.ready`. Only after readiness and a fresh lock recheck may the
   reader get its source control. A readiness failure is not source-derived
   compile evidence.
2. **Import gate.** One retained descriptor verifies the shard and ordered
   ranges; one private 988,324,688 B spool carries 15,244 frames. After reader
   exit and lock recheck, native verifies the spool digest, extent, EOF and
   backing device/identity, appends bounded frames and rotary, then consumes
   the builder at seal. No second import or tape creation. A spool, append,
   seal or ownership refusal does not clear the compile gate.
3. **First source-dependent decision: compile.** The import uses the
   checked-ranges source preflight; the consuming diagnostic compiles
   `fusefss.generated-exact-energy-ring50-q12.v1`, Decoder, `(1,2,2,151936)`,
   TensorV1, with 196 protected RMS visits. Actual Q12 coefficient and producer
   facts determine affine/range acceptance and compiler budgets. Review the
   first typed refusal and progressed timing fields, or require complete
   compilation before interpreting any scan evidence.
4. **Scan and post-scan gates.** Scan the same immutable source/program via
   BatchV1/FrozenWindow. Native prices the whole-request replay guard from
   the compiled record count before walking any kernels; `scan/replay_guard`
   clears compile but does not establish a complete scan. The walk checks
   cumulative packet prefixes before final aggregate reservation. Compare full
   work, public copy, material, cumulative frame and combined live peak against
   `2^38`, 32 GiB, 32 GiB, 8 GiB and 64 MiB, respectively.
   Compare native batch/receive and Python overlap at
   their actual ownership boundaries; do not charge native batch or receive
   twice. Record native import/compile/scan timing, aggregate RSS/minimum
   headroom and swap through retirement. A scan allocation quote is not RSS.
   Only complete scan counts price `MaterialTape.price` for original Decoder
   external-AAD v2 (max packet and capped cumulative bytes plus 40 B per
   record). Check the 32 GiB tape limit and whole-request replay rounding
   `33 * next_power_of_two(2 * records)` per holder with `records <= 2^25`.
   Compare three source owners, two tapes, two guards and reserve to fresh
   scratch-device free space. Tape/replay, window/process fit and elapsed
   full-width costs remain unknown until measured; an incomplete scan or
   `request_disk_fits_observed_free: false` cannot qualify a request.

After a complete scan, `run_pinned_quote.py` emits bounded public counters on a
proven external-AAD tape file-cap or observed request disk veto, to stderr with
a failing exit. An exception from tape pricing does not establish a cap veto.
The native refusal parser does not own this comparison.

The first full-width result is diagnostic only, even if the disk fits.
`authenticated_input_lineage_only` means the pinned executable and installed
wheel, authenticated publisher files and spool handoff, fresh bounded fd-3
terminal, independent physical geometry checks, and completed supervision
through retirement. Native `QuoteBinding::of` plus scan checks the same
compiled object. The report boundary has no independently known values for
the canonical Q12 source digest, compiled program digest, or original IEEE
stream digest. Publisher shard and metadata hashes use different byte
contracts. Same-shaped replacements of these three fields cannot be detected
from syntax or physical totals alone in that first diagnostic. The comparator
rejects substitutions when all three independent commitments are available;
its generated controls exercise this check. It does not reuse child-returned
digests as expectations or expose them in the diagnostic. All scalar
comparison output sets `qualification_eligible: false` and
`execution_admitted: false`. Reconcile the three commitments independently
before using later evidence for qualification. The ordinary checked-energy
trained request still needs its own binding and evidence.

##### Generated 1+2 commitment comparison

At `71f7664db710dcac5e90736bb473759b9e5a0390`, one locked, offline,
serial Rust 1.85.1 Cargo invocation ran exactly these two libtest selectors:

- `fss_decoder::import::tests::mixed_ieee_1_plus_2_matches_independent_source_pins`
- `fss_decoder::import::tests::mixed_ieee_1_plus_2_matches_independent_program_pin`

Both passed (0 failed, 0 ignored, 0.12 s of test time). The tiny generated
F32/F16/BF16 fixture uses 1 input and 2 selections. The source comparison
exercises `seal_source` with two frame partitions. A same-bin weight change
changes only the original IEEE digest; a crossed-bin change and a same-bin
rotary IEEE change each change both digests. The program comparison checks
the admitted semantic plan and seals the genuine checked-energy Decoder
builder with TensorV1.

| Independent generated commitment | SHA-256 |
| --- | --- |
| Original IEEE input | `c1a3fe59c1124a174a4864d2a69bc69eebf9de564d309f015781f800dfb25df6` |
| Canonical Q12 source | `15982cb0ad1e19d65de4f8f7036c4974bf7e86b1f19b5491e6af68cbe3edc963` |
| Semantic decoder plan | `f064ff8ee1153f7047635c01c0993aaae79fea5414c388ce9e09419c31a38728` |
| Compiled TensorV1 program | `c7c6c88cab1a431a80aa970dfa499762ba2d6dfe5690a25920cba74b772d8110` |

The independent program reference changes only node 2's affine proof
maximum row L1 (`14,745,600` to `14,745,601`). IEEE, Q12 and semantic
identities, numerical bounds, and the other 33 seals stay fixed. The changed
seal rebinds the ledger and yields program pin
`3a5dbb2e0d3c5c18cf54b7554bffc6cdac311a45882126058ba388ac3d0d8b3f`.
The Rust comparator rejects that alternative expectation against the same
genuine import.

Ordinary log: `target/fss-import-pins-71f7664d._cqfpdgj/cargo.log`.
Sampled peak aggregate RSS was 3,717,562,368 B (3.46 GiB); minimum
availability was 8,045,264,896 B (7.49 GiB). Pressure stayed normal and
swap usage and Mach Swapouts stayed flat through the terminal check.
The monitor and Cargo group retired, the detached worktree was deregistered,
scratch was removed, and the slot was released. This packet did not open
checkpoints, run providers, build a wheel, or execute a scalar quote or
trained request.

##### Independent full-width semantic commitment

`semantic_plan_reference.py` derives the 24-layer Qwen2 1+2 plan from the
pinned publisher config and the retained publisher-header storage inventory.
The public `tests/fixtures/qwen25_0_5b_config.json` reconstructs the exact
publisher config bytes at SHA-256
`18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45`.
The retained `target/fss-publisher-281e4180.WkjrLqlq/review/storage.json`
matches the existing attested SHA-256
`2f6d91260112711a31ddfe8cd51c2b1fb6268862a57edd5f0a21848138893cb8`.
Both complete phase inventories match its 290 BF16 rows. The independent
reference normalizes the numeric RMS epsilon and RoPE theta, preserves the
declared disabled sliding-window fields in the config wire, and checks the
ordered operations, grouped-query attention, typed per-layer KV state, tied
head and token feedback.

| Independent full-width commitment | SHA-256 |
| --- | --- |
| Normalized `pllm.qwen_config.v1` | `c3f15d3ec0180623ac2f54236c022490dd79bc6a00b5fbc4a1ffd038a43f7668` |
| Canonical `pllm.decoder_plan.v1` | `9789aca4a6a9f8623ad463f4ecf63a1608feb8c71ce1b830563566784dccd19a` |

The checkpoint-free tests reproduce these pins from the public config and
reviewed inventory contract, and exercise metadata and plan substitutions.
The reference also matched the actual retained inventory bytes. Native
comparison remains pending; the earlier metadata ACK checks physical
geometry and costs.

That semantic pin is an input to the compiled program commitment, not the
scalar receipt's `plan` field, which holds the **compiled program** digest.
The reviewed `1534c45b` source-only oracle completed and retired after
streaming the authenticated publisher ranges. It hashed ordered IEEE bytes
for `input_digest`, Q12 words for `source`, and the specified rotary encoding
for both. These accepted reference pins have not been compared with native
output and do not authorize activation:

| Full-width source commitment | SHA-256 |
| --- | --- |
| Ordered IEEE `input_digest` | `0b8e9708f8bc3c44ccaa8b1aa46d4731efdc190ba5d3f50e4b67cca63435e3d8` |
| Q12 `source` | `229f5b1f2951a1717f60b7693f0911344f40b6f5f6f590f0b78da6210d0c6671` |

The witnessed handoff records completion, worker retirement and the matching
semantic pin above. The acceptance message does not include the raw
resource summary, so elapsed time, sampled peak RSS, minimum headroom and
disk, swap deltas and final sample counters are not reported here. Source-only
telemetry cannot qualify a native scan or protected request.

##### Independent holder tape and request-device bounds

`test_checked_energy_tape_reference.py` enumerates material steps from the
public graph for ordinary checked-energy TensorV1. Fixed geometry gives two
padded rows in each selection, with active prefixes 1 then 2. It includes 196
RMS row visits and their sticky ANDs, each of the two vocabulary tournaments,
and both final unscaled validity masks. Virtual lane expansion preserves
one record per material step per holder even when wavefront groups peer
exchanges. Tiny schedule controls cover causal support and both selections;
the RMS and unclamped SiLU step counts agree with existing generated Rust
assertions. The census itself does not invoke native code.

| Full-width 1+2 quantity | Bytes or records |
| --- | ---: |
| Mandatory records per holder | 10,463,138 |
| Maximum records per holder | 11,863,970 |
| Largest packet ceiling | 43,256 |
| Cumulative packet ceiling per holder | 10,443,066,736 |
| External-AAD tape byte floor per holder | 9,240,362,688 |
| External-AAD tape byte ceiling per holder | 10,917,625,536 |
| Indexed replay file bytes per holder (same bucket for either end) | 1,107,296,256 |
| Request-device floor, including reserve | 34,763,543,936 |
| Request-device ceiling, including reserve | 38,118,069,632 |

The first selection contributes 5,228,712 records and the second 5,234,424.
Each includes 1,432,074 RMS/sticky records and 607,740 tournament records.
The final two token masks add one record each.

The census prices transport packet bounds plus 40 B per external-AAD
record. It brackets all 466,944 SiLU visits: minimum 10-bit sign predicate
without a clamp, up to a 32-bit predicate and three more steps for the clamp.
TR6 and triple packet sizes stay constant across this range; the largest
packet is the 32-chunk RMS inverse lookup. The 16 MiB packet, 32 GiB
decoder cumulative and file, and 4 GiB indexed replay file caps all clear
statically for this schedule. The replay file uses 33 bytes per indexed
slot and is separate from its live memory.

The request-device bracket is **32.38–35.50 GiB**, using the comparator's
three pinned 3,973,580,800 B source owners, two tapes, two replay files and
2 GiB reserve. A fresh scratch-device reading at or above the ceiling
closes that disk arithmetic; below the floor proves a refusal; between
the two, fit depends on the actual tape price. The 7,110,437,712 B diagnostic
launch preflight is a separate gate. A read-only December 11 `target/`
sample had 42,180,120,576 B free, 4,062,050,944 B above this ceiling; use a
fresh reading on the actual scratch device when admitting the request.
Neither the disk ceiling nor tape and
replay file caps price native scan/compile peak, live dealer/evaluator and
replay memory, or observed RSS. These are ordinary checked-energy bounds,
separate from the diagnostic profile and native parity.

Schedule tags, geometry, semantic digest, and ordered operation identities
come from public metadata. Exact tape count and cumulative packet bytes
require the ledger-tightened input range at every SiLU: its signed `/64`
floor interval sets the comparison width and whether the three-step clamp
is emitted. Those choices are uniform across all lanes and both visits to
each SiLU node for this graph.

For the ordinary compiled digest, `program_pin_reference.py` supplies the
tiny generated proof-ledger and program-wire comparison. Full-width replay
still needs these certificates; source hashes cannot substitute for them:

| Replay | Inputs and certificate output |
| --- | --- |
| Embedding and fixed public matrices | Q12 tensor extrema, maximum row squared energy, per-output-row positive/negative sums, and matrix row/column L1 and Frobenius bounds; tied output head reuses embedding statistics. |
| RMS and affine-fed matrices | Fixed checked-energy input corridor and normalized bound come from public width. Replay Q12 gamma (and zero beta), admitted gamma-scaled range/energy, and adjacent file-backed projections' original and gamma-weighted matrix certificates. Include bias bounds and prefix/complete signed50 contraction checks. |
| Rotary and downstream dots | Reuse pinned public rotary coefficients to transfer admitted range/energy. Replay dot certificates with inner width, both operand energy bounds and raw signed50 corridor for scores, attention values (gathered value column), and pointwise multiply. |
| Ordered node seals | Replay scalar interval tightening and squared row-energy propagation for every node, including local ops. Seal ordered op code, padded shape, tight scalar/energy, and optional dot/affine certificates; combine the ledger digest with Q12 source, ordinary profile, capacity, TensorV1, semantic digest and geometry. |

Replay requires authenticated coefficients but no protected inference. The
generator can feed the same independently authenticated, named BF16 ranges
through the existing nearest-even Q12 conversion, accumulating bounded
per-tensor and per-row statistics plus the gamma-weighted passes. The replay
needs the semantic graph's name/ordinal and transpose mapping, exact affine
and bias words, pinned rotary words, and the ordered per-node certificate
chain; it must verify the accepted IEEE, Q12 and semantic pins before
releasing a program digest or per-SiLU corridor census. Only digests came
out of the accepted source-only run, so its output alone cannot supply these
statistics. The tiny direct-source witness cannot bind a separate diagnostic
profile or any resolved identity it does not model. The full-width ordinary
program digest and exact holder tape counts remain unpinned.

PUMA still needs the sealed proof-free leaf wired through compact RMS/rotary
caller query and control accounting. Its current universal validation quote
charges 806,701,248 visits per call versus 1,198,272 previously. A measured
whole-request debit including those callers under the original SOURCE cap
remains the feasibility gap; isolated leaf/control passes do not close it.
