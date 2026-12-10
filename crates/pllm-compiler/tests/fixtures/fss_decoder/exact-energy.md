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

The next packet defines a real Plan/Wavefront/file-transport quote and
protected two-role boundary cases. The A50 Rust packet was neither built nor
run here. Generated affine is unity with zero beta; a later profile must bind
real affine and explicitly preserve zero on refusal if nonzero beta is used.
Do not route either alternative from the current profile.
