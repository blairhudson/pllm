# Compact PUMA I64LE source owner

**Decision:** Do not wire the typed EOF path for pinned Qwen 4+2 yet. Even
with the counterfactual constructor reprice and zero signed-byte statistic
work, the existing scanner and singleton block certificates exceed the
unchanged source-work allowance. Batching cuts norm work, but the path with
independent verification of encoded backing at the existing fixture rate
still exceeds the cap.

Reproduce from public geometry:

```sh
python examples/benchmarks/puma_scanner_geometry.py --qwen-4-plus-2-ledger
```

## Source-work floor

All numbers are logical work units on the same source ledger as `39a67e52`.
The successful path alone disproves fit for this composition. These are
source-level counts, with conservative layout minima for the pinned 64-bit
target. They are not native timings or a funding quote.

| Work after hypothetical constructor reprice | Units |
| --- | ---: |
| Contingent room | 89,006,597,311 |
| 22,044,672 Q/K matrix and bias block-scan singletons, partial entry/value/adapter costs only | 78,831,747,072 |
| Fast scanner F32 input, Q18 output and its own SHA input views | 9,438,822,400 |
| Fast scanner full-frame scratch initialization and wipe | 7,551,057,920 |
| Calls and visits for both byte writers, excluding typed slot work | 6,518,718 |
| Signed-byte maximum for I64LE-only consumers | 0 |
| **Added lower bound** | **95,828,146,110** |
| **Deficit before remaining controls** | **6,821,548,799** |

`source/compact_publisher_scan_quote.rs::norm_envelope` composes the rates
from `source_norms.rs::scan_work_rates`. The lower bound uses only its per-success-word terms: the
`BlockScan` owner takes/restores on each singleton, and the adapter calls the
ordinary `integer_bounds::MatrixScan` entry and value bodies. It excludes all
768 certificate finishes, column scans, lifecycle, scanner-to-norm bridges and
refusals. The `fixed_lane_v1` quote excludes the fast frame's data views and
scratch. The writer's SHA views and the independent 1.976 GB raw rehash are
already in the previous floor and are not charged here a second time.

The two exact byte-write leaves still owe `241,434 × 46 × F`, with `F` from
the actual byte-writer slot census, plus byte-file lifecycle v1, directory
and adoption/EOF controls, reader/retirement sponsorship and remaining
scanner work. `PublicByteFile` has `()` metadata; it neither computes nor
claims `max_i8`. I64 lower/upper, row statistics and block certificates still
run. `PublicFile` and its exact max remain mandatory for Paged consumers.
Using the existing block-stat writer instead would still compute that max;
its expanded reducer quote alone is 5,869,581,842 units per full frame.

Even replacing the scanner's successful SHA input view with verified writer
SHA would remove only 3,775,528,960 units from this lower bound. That leaves
at least 3,046,019,839 over before open controls and before any extra
accepted-prefix fault work. The next meaningful experiment is a bounded,
frame-span block-certificate append that reuses the already checked Q18 words
and takes/restores the norm owner per block span, with the same exact
certificates, failure retirement and no second decode. Quote the new owner
and all mandatory tail work together before considering admission.

## Frame-span follow-up

Use the existing `source_norms.rs::BlockScan::{new_exact, append_exact, finish}`
owner from PUMA's collector. `append_exact(offset, &[i64])` already splits at
block boundaries and consumes a `norm_bounds.rs::MatrixScan` adapter per
completed block. Stage at most one checked Q18 frame in bounded, zeroizing
I64 scratch. Have the scanner and writer consume that same validated data,
without a second F32 decode or an unaligned cast of encoded bytes. Call the
norm owner once after full frame conversion, before either writer commits.
On a late encoder refusal hash only its valid prefix for diagnostics; a
later norm refusal cannot commit either writer or publish certificates.
Retire the whole collection on a writer refusal even if one writer already
wrote physically. No native scanner or shared-owner changes were needed for
the generated control. The shared contracts a later implementation touches
are listed below; the norm owner and core `MatrixScan::append` slice API
already suffice.

| Pinned count | Frame spans |
| --- | ---: |
| Norm scalar values (still visited) | 22,044,672 |
| Outer `BlockScan` appends | 5,424 |
| Inner `MatrixScan` appends | 5,760 |
| Splits inside frames (all from Q/K biases) | 336 |
| Frames continuing a partial block (Q/K matrices) | 4,992 |
| Short tensor-end frames / short final blocks | 48 / 0 |
| Row closes / block finishes / successor constructions | 49,152 / 768 / 672 |
| Column initialization visits / finish column reads | 344,448 each |
| Initial norm owners / final validations / retained-block validation visits | 96 / 96 / 768 |

The ledger preserves all checked core value work. It uses the earlier
`K_N` partial slot budget per span until the outer-frame and inner-split
rows have separate rates. This is a partial model, not a new admission
quote; old `exact_work_envelope` still multiplies singleton rows by values.
The split quote must charge the outer transaction/entry once per frame, the
span/adapter/inner entry once per contiguous span, the inner value once per
word, and exact row/finish/construct/guard rates on the counts above.
The union for a failing frame takes the maximum reached prefix plus its
terminal chain: last encoder refusal, later span/checked norm refusal,
finish guard or successor refusal, then either writer failure. Retire the
live inner, source shell, retained records and both dependent file owners
once per reached branch. Distinct scratch, layout-query and exact-boundary
control slots still require pricing.

| Added work above the 892.231B typed floor | Units |
| --- | ---: |
| Span norm partial (includes core row closures) | 23,744,494,080 |
| Fast scanner views and scratch | 16,989,880,320 |
| Both byte writers: fixed-slot minimum only | 4,271,208,894 |
| Room remaining before verified encoded backing and open terms | 44,001,014,017 |
| Independent encoded reread/SHA at existing fixture rate | 253,478,432,768 |
| **Deficit at that rate before open terms** | **209,477,418,751** |

The encoded check copies the raw-receipt tariff (one authorized exact
positional attempt, 64 units/byte plus controls), sized to 120,717 frames
of up to 32 KiB over 3,952,262,144 encoded bytes. It is additional to the
unchanged raw rehash. This is a checkpoint-free comparison at a concrete
existing fixture tariff, not a minimum cost for SHA-256. Even before open
terms, the nominal encoded byte rate would need to be at most 10 whole
units/byte at the same fixed controls. No cheaper qualified corruption
check or fit is established. Replacing the raw independent check with the
writer digest, or authenticating the encoded file by cached digest only,
would not preserve the contract.

| Open owner term | Success-path census and pricing boundary |
| --- | --- |
| Byte writer lifecycle | 580 creates and 580 typed finishes (two files per tensor), plus logical control bytes above the priced minimum for 241,434 writes. Compose `public_byte_file_lifecycle_logical_quote_v1`; keep filesystem/directory work and failure retirement explicit. |
| Receipt ingress | 290 consuming moves and ordinal/key/shape/root/directory/backing checks; raw proof and inline gamma already in prior floor. Close raw backing after its last read. Keep actual map moves, lookups and scope/role binding charged. |
| Typed EOF | One complete cursor/map fence with 290 tensor bindings and transfer to the finalized owner; no typed EOF body exists to price yet. Authorization for role/epoch and any reader keepalive are separate from tensor binding. |
| Retirement | 290 raw and 290 encoded file backing releases over the full lifetime, with actual handle/last-reader and directory/controller costs. Failed prefixes substitute pending-writer discard or a shorter installed census; close backing before release of its sponsor with no work refund. |

Run the same Python experiment without flags for generated control results.
The 134×67 case (17-row blocks) crosses rows and block boundaries, leaves
a 786-word frame tail and a short block, and matches independently decoded
Q18 bytes, SHA-256 and all eight certificates. Final-word NaN, range and
injected norm refusal commit only the first 8,192 words and produce no
final result. Separate EOF controls reject same-Q18 raw signed-zero
mutation, same-length encoded mutation, truncation and incomplete EOF.
This models the leaf and EOF verdicts; it does not qualify native receipt
authority, resource retirement or contraction.

## Proposed ownership seam

1. **Issue:** Use the existing directory-sponsored typed byte writer for the
   encoded I64LE half. The scanner independently certifies Q18 length, digest,
   numeric bounds, row statistics, block certificates and inline gamma
   equality. Finish must agree with the scanner's digest and exact extent.
   Move raw and encoded backing in a private, non-cloneable receipt. Bind the
   genuine source instance/root, directory, source lock, request/worker role
   and tensor ordinal/key/shape. Pin backing by owner transfer and retained
   identity, without path reopen or digest-only alias credit.
2. **Adopt privately:** Extend the existing consuming `CollectedReplay`
   receipt ingress; take the importer before any fallible step. Reuse
   `AuthenticatedScannerReceipt` privately, preferably carrying the checked
   owner in the token so another backing cannot be supplied after the check.
   Prepay the exact same-root verification. Independently reread and SHA-256
   the raw F32 extent, including signed-zero bits; any short read, digest
   mismatch, wrong order/root/role or duplicate receipt retires the whole
   import and its remaining receipts. Never retry or return work credit.
3. **Finalize once:** `public_source.rs::PublicSourceImport::finish` currently
   rejects `InstalledI64LeOutput`. Add a distinct consuming typed EOF branch:
   require the final cursor, zero offset, no pending writers/norm scan,
   complete authenticated file census and exact key/digest/size bindings.
   Move a single map into a finalized PUMA owner; do not install a second
   `PublicFile` map or mint a generic bytes-to-coefficients conversion. Reuse
   `source_entry.rs::PublicSnapshotOwner` and
   `source_snapshot_directory.rs::SourceBackingSponsor` custody. Keep the
   pending reservation until the real successor sponsor exists. Close files
   before directory/token retirement; the last backing or reader keeps the
   sponsor. Audit updated inline sizes, maps and overlaps independently.
4. **Borrow from the sealed request:** Preserve `compact_custody_candidate.rs`
   and `compact_request_sealed.rs` source-instance and same-origin/epoch
   checks. The existing request dispatch supplies role and epoch authority;
   an immutable source can serve the authorized epochs through borrows,
   without issuing a fresh receipt or detached reader authority per epoch.
   Route only PUMA's `runtime.rs` product and `lookup.rs`/`trie.rs` selection
   consumers through an authorized I64LE reader. Keep existing scalar-read
   and frozen-reader restrictions. Use existing geometry and contraction
   bodies; keep the tied lookup/readout tensor under one owner.

The immutable backing contract is part of this design: finalized handles
expose no writer, path or descriptor. The writer compares input SHA to the
scanner commitment; that comparison cannot detect same-length mutation of
encoded bytes on disk after sealing. Exact positional reads detect short
backing; fail closed before share publication and clear partial accumulators.
To reject post-seal same-length encoded-storage corruption, verify encoded
backing independently against the commitment before use and establish
immutability across verification and use, or authenticate reads. Prepay that
work separately; cached size/digest cannot satisfy this check. The floor
above excludes this cost and already exceeds the allowance.

## Shared boundaries and validation

- `crates/pllm-core/src/streamed_matrix.rs` already has generic private
  contraction bodies and generated-only `multiply_public_byte_for_tests` and
  `accumulate_public_byte_rows_for_tests`. The production byte-reader surface
  is a shared contract: `crates/pllm-compiler/src/fss_decoder/runtime.rs` uses
  this module's matrix geometry/resident contraction. Coordinate before
  changing it. `crates/pllm-core/src/public_file.rs` and `resident_fd.rs`
  are shared custody interfaces; use existing byte writer and directory
  sponsorship, with no new raw FD lease. A cloneable `FileLease` or
  `PublicByteFile` does not convey request or receipt authority.
- `python/pllm/runtime/{checkpoint_shards,source_io}.py` and
  `crates/pllm-compiler/src/original_source.rs` are shared source roots; leave
  their admission, locks and ledgers intact. FuseFSS uses its distinct Q12
  import and cannot accept a PUMA Q18 receipt.
- A generated continuation should compare bytes/digest and exact contraction
  and selection across odd-row/frame crossings and a short tail. Include
  signed-zero raw mutation, encoded finish mismatch, distinct backing with
  equal hash, truncation, foreign role/epoch/root, duplicate and incomplete
  EOF. In every refusal assert no publication, no retry, exact child charge
  retirement after backing, and preserved cumulative work debit.
