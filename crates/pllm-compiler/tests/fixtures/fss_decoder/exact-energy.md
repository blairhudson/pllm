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
protected conversions are limited to 64-bit words. One exact decomposition is
`x = lo + 2^25 hi`, with unsigned 25-bit `lo` and signed 25-bit `hi`. Compute
`lo²`, `hi·lo` and `hi²` in widened arithmetic, reduce each component across the
row (each sum fits signed 64), then compose signed shifted terms with protected
carries into the wide nonnegative energy. Secure limb extraction, carry and
comparison, sticky validity, and zero selection still need lowering and prices.
Do not square the original A50 word: e.g. `(2^25)²` aliases zero.

A cheaper exact alternative applies a protected necessary coordinate test
`|x| <= floor(sqrt(2^49 - 2))`, independent of width. Mask failing coordinates
before signed extension and squaring, and include the membership conjunction
in the row validity. Now the width-896 sum plus epsilon fits unsigned A59;
compare there before narrowing. This accepts sparse rows excluded by the old
`floor(sqrt((2^49 - 2)/896))` guard. Existing balanced membership, sign
extension, multiplication, public addition, unsigned comparison, and selection
are reusable; a new jointly bound proof for the A59 reduction, narrow-after-
check, and final mask is still needed. No branch or record count may depend on
private acceptance.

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
