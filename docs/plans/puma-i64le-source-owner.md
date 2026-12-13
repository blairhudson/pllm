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

## Encoded integrity and tariff audit

There are three different checks. The Python source lock binds the original
checkpoint files; `ScannerReceipt::verify_raw` authenticates the exact
canonical F32 snapshot backing independently on the original request ledger
(a signed-zero change can leave Q18 unchanged). Keep both. The encoded
scanner/writer agreement authenticates the Q18 bytes passed to the writer
and the expected tensor extent. It cannot detect a later change in file
contents. Encoded backing verification must compare bytes from a trusted
read to the scanner commitment and either retain those very bytes through
use or cover every later read. A successful reread followed by ordinary
reads is insufficient if backing can change between them.

| Existing path | What it supplies | Encoded integrity gap |
| --- | --- | --- |
| `public_file.rs::PublicByteFile` and `finish_typed` | Private temporary file, exact logical length and SHA of accepted input, cloneable backing retention | Anonymity, `stat`, read-only API and cached SHA are not content sealing or live authentication. |
| `public_file.rs::read_authorized`, `resident_fd.rs::FileLease`, `verified_source/raw_owner.rs::RawTensor::read` | Bounded I/O authorization, descriptor retention or source-root and backing identity checks | These do not authenticate bytes returned on each read. `RawWindow` authorizes original raw bytes only, and a new file lease gives no receipt authority. |
| `streamed_matrix.rs::accumulate`, compact scalar reads in `runtime.rs`, lookup and trie selection | Consumers already decode from the same buffer filled by I/O; the streamed matrix path clears output on read failure | No digest gate. Read order/extent can differ: 64 KiB sweeps, partial/row reads, repeated epochs, and tied lookup/readout. A one-shot sequential SHA at first use cannot prove global coverage or protect later reads. |
| `gated_tensor.rs` verified-chunk decode | Reads, hashes, then decodes a single buffer with sequence checks | Distinct ordered transport representation; no pinned Q18 frame commitment table, arbitrary-offset authorization, typed EOF, or PUMA tariff. |

No existing owner combines immutable/authenticated encoded backing, full
prepublication validation, and every compact consumer. In particular,
authorized descriptor operations are not a shortcut to content verification.
The current native witnesses for `PublicByteFile` therefore do not justify
removing the serialized pass or the late-corruption check.

### Existing tariffs and the counterfactual

Let `B = 3,952,262,144` encoded bytes, `N = 120,717` frames,
`T = 290` tensors, and `F = 32,768` scratch bytes in the proposed
encoded verifier. The conditional post-constructor room is
`981,237,601,855`; the common typed floor leaves `89,006,597,311`.
The span/writer partial above leaves `44,001,014,017`. All three figures
are on the same request ledger, with the existing raw SHA charge retained.

- **Independent verification at the receipt fixture tariff:** `64B +
  4096(N+T) + 4FT = 253,478,432,768`. Even treating *all* other open
  costs and the span/writer partial as free, the **64B byte charge alone**
  exceeds the full contingent room by **163,938,179,905**. With the
  recorded span/writer partial and verification controls, the deficit is
  **209,477,418,751**. These are tariff bounds, not inherent SHA costs.
- **A split read/hash tariff has concrete precedents but is unqualified.**
  `source_entry.rs::collected_raw_read_work` tests `len + 1` on the
  same ledger for a read proposal only; the Core read facade explicitly
  excludes qualified control pricing. `public_byte_write_logical_quote_v1`
  counts one SHA input view per byte, with SHA internals opaque.
  `verified_source/raw_owner.rs::PassLedger` independently counts read
  bytes, read calls, SHA input views (in its write leaf), and `128+32`
  per finish; `RAW_WINDOW_WORK` separately funds `8*FRAME + NAME + 256 +
  4` for a different fixed-window owner. None qualifies a PUMA
  read/compare/wipe transaction at a transferable units-per-byte rate.
- Keeping `4096(N+T)+4FT` and substituting one read byte plus one SHA-input
  byte for the `64B` would count **8,438,179,840** and leave
  **35,562,834,177** after the span/writer partial. This is a sensitivity
  calculation, not a charge to use. It requires a new source-level bound
  for the actual reusable scratch, positional read and exact attempt
  guard, SHA update/finalization, compare, retirement, and publication
  endpoints, plus an immutability or authenticated-use witness. No native
  SHA/I/O claim follows. Neither this diagnostic nor the nominal 10
  units/byte ceiling establishes fit.

### Lifecycle reconciliation

The following is a composition recipe, with existing quote selectors and
open imports marked. It must be funded before the corresponding work on
the same root, including the longest reached failure prefix. Amounts from
different scopes must not be added twice.

| Phase | Charge and disposition |
| --- | --- |
| Bootstrap and directory | Existing admission/ENTRY stays charged. Conditional constructor repricing requires its own proof; typed descriptor, quote-result and map/sponsor overlaps require a fresh quote. For concrete directory calls use `directory_interior_logical_quote_v1` with the actual `OwnedFallback`, `OwnedPendingRaw` or `DirectRaw` selection, at most three path calls and one check per create; creation/latch, lease and last-directory retirement remain separate. |
| Stage and seal | 580 computed byte-writer creates and 580 `finish_file` quotes using `public_byte_file_lifecycle_logical_quote_v1` (select authenticated create if provided an expected digest up front, never both). Charge 241,434 byte writes at `27+46F_writer+2*len`, with `2*len` already in the common floor. Charge actual extent and independent scanner/writer digest comparisons, scan/proof setup, bounded scratch, 96 norm lifecycles and span/record retirement. Exact scan, frame-control and directory/native boundaries remain open. |
| Receipt | 290 one-use moves with original instance/root, directory, request/role, tensor ordinal/key/geometry, commitments and backing checks. Raw SHA and inline gamma checks stay in the common floor. Pay receipt issue/binding, actual map operations and consumed/unconsumed owner retirement. Typed encoded backing checks cannot reuse a raw read capability or debit. |
| Encoded verification | Existing fixture tariff above disproves fit for the serialized encoded pass. A different tariff needs an owner-specific quote; runtime-only verification also needs the actual complete coverage, read counts and authentication work on every touched frame, including repetitions and range amplification. |
| EOF and consumers | One consuming typed EOF with all 290 typed bindings, final cursor/extent, no pending writer, manifest and sponsor transfer, then role/epoch and reader authority. No typed body exists to price. Existing tested replay deliberately refuses typed EOF. A strictly global EOF check cannot be deferred to computation. |
| Success and refusal retirement | Charge `release_snapshot_handle` for each raw/encoded snapshot handle (580 base owners, plus any copies) and `release_last_file_backing` once per file (580 total), followed by actual last-directory/root/controller and record/reader release. Use `discard_pending_file` only for still-pending owners; write and finish refusal already own failed-leaf retirement. Use the maximum valid prefix plus actual remaining owners, with no retry or work refund. |

For the two-file success composition, using `total_work()` on each
`File,()` lifecycle quote, the priced local writer lifecycle contribution
is `580 × (create + finish + release_handle + release_backing)` before
extra handle releases and actual directory interiors. The directory bound
at the creator boundary is `1,740 × path + 580 × check`, plus directory
lifecycle. Neither symbolic amount includes opaque internals or a
typed-EOF implementation. An exact numerical sum for *all* terms does
not exist on current source; replacing the open terms with zeros would
invalidate an admission conclusion, but cannot rescue the existing
64-units/byte comparison.

### Smallest structural redesign

Keep files, the raw receipt pass and the existing full-tensor Q18 SHA.
Introduce a PUMA-private checked-frame lender at the receipt-to-reader seam:
scanner certifies frame commitments over the same Q18 buffers, binds them
to tensor ordinal, offset, exact length and request/source owner, and moves
the private commitment table with the single-use receipt. A read obtains one
bounded frame, checks it, then lends only that same buffer to contraction or
selection. The table alone is at least `32*N = 3,862,944` retained bytes
per full source, before keys, binding and ownership; producer hashing and
consumer hashing both cost work. Partial/random access, late mutation,
tail/EOF, repeated reads and cancellation need explicit verification and
retirement tests. This avoids a separate read pass **only** if publication
is fenced until complete encoded coverage is established and all later
reads stay authenticated or consume the exact bytes already verified.
Existing partial/out-of-order compact consumers have no such coverage
guarantee. If the contract demands *physical verification at importer EOF*,
the least change is to keep the independent pass and qualify its narrower
read/hash quote while proving stable backing through use; otherwise a
genuinely sealed checked-byte backing is needed. Holding the verified tensor
bytes in ordinary resident memory would itself require 3,952,262,144 bytes
per full source before other demand, so it cannot be treated as a free
fallback. There is no qualified route or end-to-end fit yet.

Discarding the encoded store and only quantizing verified raw windows
would also avoid encoded storage corruption, but reintroduces conversion
on runtime reads. The existing checked collector plus repeated installed
replay writes already owe `546,605,794,424` for the replay writes alone.
A writer-free raw-reader redesign cannot claim that write savings pays
for runtime F32 conversion, certification and repeated role/epoch reads;
it has no equivalent priced consumer in current PUMA.

## Physical EOF and verified lending design

**Ingress seam.** `source_entry.rs::CollectedReplay::adopt_scanner_receipt`
checks the original root/directory, calls `PublicSourceImport::check_scanner_receipt`
for the importer cursor and ordered manifest, and independently verifies
the raw backing before adopting encoded backing. Keep all those checks,
including inline gamma equality and exact raw SHA. `PublicSourceImport::finish`
currently refuses the test-only typed owner; ordinary `PublicSource::check_files`
only checks cached digest and size. The new private typed EOF must consume
the pending owner *before* compact admission can attach public custody:
`SourceRequestImport::finish` → `sdk.rs::finish_compact` →
`compile_compact_storage` / compact sealed attachment. Keep the existing
role, epoch, source-instance and request-commitment checks; never synthesize
a `PublicFile` or expose an `Arc<PublicByteFile>` as an alternate read path.

**Consumer seam.** Carry a private coefficient owner through compact sealed
storage and prefer one bounded reader adapter at the existing `PublicSource`
consumer edges, with legacy dispatch unchanged:

| Edge | Coverage and failure requirements |
| --- | --- |
| `runtime.rs::word` | File-backed public gather reads one eight-byte word. Authenticate its containing frame, then decode that subrange; check the index before multiplying by eight. Generated public values and local slices keep their own owners. |
| `Kind::PublicProduct` → `public_source::multiply_components` → `streamed_matrix::multiply` | Full scan, currently in 64 KiB buffers; feed checked 32 KiB spans in source order, with unchanged coefficient index, orientation, and both replicated components. A read failure retires/clears the whole partial product before `store_local`. |
| `Active::Lookup` → `BulkLookup::finish_step` → `accumulate_rows` | After a selector tile completes, borrow only its public row range. Authenticate full intersecting frames and use only the requested bytes. Ranges can straddle a frame; preserve accumulated ring64 values until complete or retire the entire lookup output on refusal. |
| Trie constructor / `TrieLookup::finish_inner` → `Step::Stream` → `accumulate_rows` | Retain source-owner/digest/extent validation each step. Range derives from the public stream cursor, not private selector values. Tied lookup/readout share backing only where the sealed graph proves the same tensor; they do not inherit an earlier verification. |

**Publication transaction.** One non-cloneable receipt per ordered tensor.
The scanner's sealed private table binds exact ordered `(offset, len, SHA)`
entries to that tensor, receipt identity and exact backing, with no
caller-supplied table or handle. Require exact file size from the descriptor
before and after scanning (including no trailing bytes), exact reads of all
`[0, 32768), …, [last, extent)` spans, checked cursor advances, valid
last-frame length (no padding), and independent full-tensor SHA on physical
bytes. Compare the sealed manifest graph/digest/geometry and require the
last tensor, zero offset and no pending writers/norm state before publishing
anything. An implementation can check only the full SHA at EOF if scanner
table creation/binding is trusted; the generated control also checks each
entry at EOF. EOF coverage on a mutable file proves only what each read
observed. If the required contract is that the **whole backing is still
verified at the instant of publication**, enforce write exclusion over the
complete EOF and commit interval; repeated `stat` and pread cannot do this.

**Use and lifetime.** Lend an immutable slice via a lexical callback with
no escapable buffer reference or file descriptor. Scratch has one writer
before authentication and no writable alias during use. Role/epoch/reader
authorization is distinct from content authentication. Re-read and recheck
every touched frame after its loan ends; reuse only within that same loan.
A mutable file can change after pread without changing the lent bytes, but
the next intersecting read must reject corruption before decoding that
frame. Wrong owner/ordinal/extent, short read, I/O failure, digest mismatch,
late consumer refusal and cancellation retire the pending or active owner,
invalidate remaining loans, and discard partial private results before
publication; no retries, refunds or legacy fallback. Backing, table and
scratch charges outlive their last borrower, including workers and tied
uses; do not revoke a live borrow by dropping its funding.

**Conservative budget decision.** For the disk-backed transaction, the
current comparable EOF debit already requires `253,478,432,768` (one
read/full SHA per encoded tensor, using the receipt fixture profile).
The span composition requires at least `937,236,587,838` before encoded
EOF; together they require **1,190,715,020,606** against **981,237,601,855**
after conditional constructor repricing. This prices a smaller prefix
than the full lender, so refusing it is conservative before any allocation.
For a full quote, in addition to the lifecycle table above, compose:

1. **Issue**: one extra frame digest per encoded frame while bytes are in
   scanner custody, including 3,952,262,144 SHA-input byte views, 120,717
   finalizations, 3,862,944 digest bytes written/retained, table metadata,
   allocation and worst-prefix cleanup. A separate frame SHA at physical
   EOF, if selected, incurs a second set of hash/compare costs there.
2. **Publish**: bind table/descriptor ownership, two extent observations
   per tensor, full scan/hash/compare, typed manifest/reader transfer, plus
   the unreachable-tail and retirement costs from the lifecycle table.
3. **Reuse**: for each authorized nonempty read range `[a,b)`, count
   `floor((b-1)/32768) - floor(a/32768) + 1` frame attempts. Sum exact
   intersecting *physical frame lengths* across every scheduled role,
   operation and epoch, counting repeated ranges and boundary frames
   again. Price each frame's positional call/debit, read bytes,
   hash update/finalization/compare, immutable borrow/slice and its release;
   price extent checks, scratch initialization/wipe per actual lifetime,
   checked range/cursor and cancellation controls, and failure retirement.
   An eight-byte read can require 32,768 authenticated bytes (4,096×).
   Reserve the failure prefix before backend/file custody and charge the
   real runtime owner separately unless it already shares this ledger.
   No runtime source-read schedule or qualified accounting owner exists
   for this path, so there is no complete numeric approval quote.

Keeping the exact verified buffers from EOF would remove repeated hashing
but requires at least **3,952,262,144 resident bytes** even for one source.
`MAX_PROGRAM_BYTES` and `MAX_ALLOCATION_BYTES` are both 67,108,864 bytes:
the buffer floor alone exceeds either by **3,885,153,280 bytes**. The
smallest potentially viable architecture is disk backing plus the private
lender, write exclusion for physical EOF if required, and a qualified
read/hash/lifecycle quote under the existing budget. Neither architecture
is admissible on current evidence.

`python3 examples/benchmarks/puma_verified_frame_lender.py` checks the
protocol against generated odd-row and tail bytes using actual temporary
files and positional reads. It exercises full physical EOF, exact
Q18/ring64 parity, mutation during a loan followed by refusal on reuse,
late corruption/truncation/trailing bytes, backing alias, signed-zero raw
corruption, order/replay and cancellation. Python bytes model a lexical
loan; the control does not prove Rust borrow/close behavior, write
exclusion, a tariff, or native throughput.

### Same-read EOF and private use

**Decision for 4+2: no fit under current accounting.** The latest compact
publisher work still has separate fixtures: `019aad7c` checks short frames
in the fixed scanner lane, `ea7bfbd6` moves a typed *raw* backing
but still adopts a legacy `PublicFile`, and installed I64LE replay exercises
the real EOF refusal. None supplies typed EOF authority or sealed encoded
backing. The live constructor debit alone misses its remaining budget by
**4,928,484,502,209** units. Even removing the vocabulary-square operand,
unchanged legacy full-frame append and seal still exceed the entire
1,000,000,000,000-unit ceiling separately. The following grants hypothetical
repricing of those phases to isolate the lender.

The same physical encoded read can feed the full-tensor EOF SHA, the frame
check, and an **ordered private** fold. Stage the fold's result until all
tensors pass physical EOF; release the frame after that one visit. This
removes a later read for work actually done during the visit, plus any
consumer staging copy. It cannot remove the physical encoded EOF read:
hashing the scanner's pre-write buffer does not see the backing. Compact
execution also attaches custody after EOF, can read out of order, and can
revisit the tied table. A later borrow must reauthenticate physical bytes
or keep the exact verified backing under an immutability guarantee; a
prior successful visit is not a reusable authorization. Re-converting
independently checked raw bytes without creating encoded backing changes
the physical encoded EOF contract and would also need a separate exact
conversion/replay quote.

| Pinned estimate | Quantity |
| --- | ---: |
| Original canonical raw physical verification (unchanged fixture charge, already in the floor) | 1,976,131,072 bytes / 126,987,038,720 work |
| Source and writer partials before encoded EOF, including that raw charge | 937,236,587,838 work |
| Room under the conditional ledger | 44,001,014,017 work |
| Physical encoded EOF, byte component alone at 64 units/byte | 3,952,262,144 bytes / 252,944,777,216 work |
| **Deficit even with zero later reads, EOF controls and extra copy work** | **208,943,763,199 work** |
| Deficit using the complete existing fixture tariff for that pass | 209,477,418,751 work |
| Frame SHA payload + inline gamma + retained norm values (one copy; owners/maps/handles extra) | 3,862,944 + 351,232 + 36,864 bytes |
| One raw F32 window / one per-use encoded Q18 window | 16,384 / 32,768 bytes |
| If both windows overlap / if typed I64 and separate LE output also overlap | 49,152 / 81,920 bytes |
| Extra consumer staging copy with same-buffer lending | 0 bytes per frame |
| Exact verified Q18 payload retained through future reads, excess over 64 MiB | 3,885,153,280 bytes |
| Tied table alone, excess over 64 MiB even if granted the entire cap | 1,021,968,384 bytes |

File payload is separate from resident allocation: the two physical files
per tensor total 5,928,393,216 bytes across the source. The bounded windows
alone fit; that is no proof for the remaining map, owner, directory,
retirement, quote/control or concurrent-reader charges. The deficit is a
bound for the carried-forward tariff, not an intrinsic cost of hashing.
The cheaper read/hash sensitivity above remains unqualified.

**Generated measurement:** `python3 -B examples/benchmarks/puma_verified_frame_lender.py`
passes 12 controls. An EOF fold across two tensors uses three actual
positional reads (32,768, 2,080 and 56 bytes), with no separate consumer read.
A later full traversal repeats all three. The folded ring64 values match
the independent bit-level Q18 oracle, including signed fractional inputs
(source conversion truncates toward zero) and negative zero. Late
physical corruption of the final tensor refuses the fused operation before
it returns any result. This is a private generated fold, not a compact
runtime reorder, durable immutability witness or native custody test.

### 128 KiB slabs and reuse limit

The generated [slab comparison](../../examples/benchmarks/puma_verified_frame_lender.py)
in `0cfe78fd` preserved exact Q18 and signed-zero parity and cut positional
reads for one 128×896 lookup tile from 28 to 7. The
[public 4+2 geometry replay](../../examples/benchmarks/puma_scanner_geometry.py)
models issue/use windows falling from 120,717/307,808 to 30,270/77,060.
It still visits 10,081,976,320 encoded bytes per owner. The break-even
tariff moves from 2.7258 to 2.8114 work per byte before open costs, or
2.5298 with the extra physical EOF digest view. These are conditional
ledger calculations; the generated tile did not measure native costs.

Even granting the entire 64 MiB owner cap as free verified reuse at each
of the six lookup/body/head sweeps, across lifetimes the current owner
does not support, the fixed 64-work/byte charge gives:

| Optimistic per-owner 4+2 bound | Work | Over conditional budget (981,237,601,855) |
| --- | ---: | ---: |
| I64LE: `64 × (1,976,131,072 raw + 3,952,262,144 encoded EOF + 8 × 1,260,191,744 matrix lanes − 6 × 67,108,864 cached bytes)` | 998,865,534,976 | 17,627,933,121 |
| Virtual BF16: `973 × 471,940,992 scan lanes + 351 × (1,260,191,744 matrix lanes − 6 × 67,108,864 / 8) + 64 × (2 × 1,260,191,744 − 6 × 67,108,864)` | 1,019,394,218,368 | 38,156,616,513 |

The I64LE bound excludes scanner, control and bias work. The virtual BF16
bound uses the [row-span model](../../examples/benchmarks/puma_bf16_row_spans.py),
counterfactually drops both independent physical EOF obligations, grants
free Q/K scanner work, and gives the full cache discount separately to
decoding and authentication. Both components already share reads within
a sweep, and feedback from the tied head determines the next stochastic
prefix. A checkpoint-lock scan cannot authenticate later reads from a
mutable backing.

Schedule fusion alone therefore cannot admit either modeled route. A new
route would need a qualified read/authentication tariff or a reviewed
source-, request-, and role-bound BF16 backing contract that replaces both
physical EOF checks while preserving exact signed-zero and Q18
truncation semantics, authenticates later reads, and also reduces
scanner/decode work.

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

### Generated observed-byte discriminator

`compact_publisher_authenticated_read.rs` adds a macOS Rust test seam for
one generated tensor spanning up to two 128 KiB slabs. After the collector
reaches the end with no pending local writers, scanner, gamma or norm state,
the fixture moves its real raw/encoded pair once. Source plan, controller,
directory and collection reservation stay borrowed. The receipt binds
source, composition, session, role, epoch, ordinal, key and shape. Role and
epoch come from the fixture; the original prefill and decode graphs must
both name the same key for token lookup and tied output head.

Issue checks physical raw bytes and exact Q18 conversion against physical
encoded bytes in one scratch allocation. It retains a private ordered
slab-digest census under the original root. EOF consumes that receipt,
validates the exact census (including the unpadded tail), and independently
reads every encoded slab once. It checks both the slab digests and the
whole physical encoded SHA against the manifest. Descriptor identity and
actual extent must agree at both EOF boundaries. The resulting observed
owner authorizes lookup and then readout as separate one-use edges. Each
edge rechecks its scope and rereads the same backing into one lexical
scratch for its own digest checks and loans. Nothing is published by the
borrower. Failure, cancellation and unwind retire the attempted owner
without refund. Authorization callbacks are followed by a second
cancellation check before descriptor I/O; positive short reads cannot
authorize another physical attempt.

For the **131 × 130** tied fixture, issue covers **68,120 raw bytes** and
**136,240 encoded bytes**. Incremental closure reads **131,072 + 5,168**
encoded bytes in two positional attempts, plus two extent/identity
observations. Its generated integer debit is:

| EOF increment | Units |
| --- | ---: |
| Read destination, slab SHA input and full SHA input (one view each) | 408,720 |
| One slab initialization and wipe (128 KiB each) | 262,144 |
| Two reads and two observations (4,096 each) | 16,384 |
| Two table entries and digest comparisons (48 + 32 each) | 160 |
| Two slab finalizations, two table/control slots, one full finalization, one terminal/retirement slot (4,096 each), plus 32-byte full comparison | 24,608 |
| **Total** | **712,016** |

Issue and each tied pass debit **1,217,560** and **579,840** respectively
on that same ledger. On 64-bit targets the two-entry census (104 bytes)
and its charge (16 bytes) overlap one scratch (131,072 bytes), `Vec`
metadata (24 bytes) and scratch charge (16 bytes): **131,232 incremental
charged bytes**. Those coexist with both retained snapshot handles and
backings and the collector, directory and collection reservation already
held by the fixture. No overlapping scratch or duplicate file map. Slot
costs are fixture allowances; native File/Arc destruction, directory
retirement and general failure-prefix pricing are not qualified by them.

This authenticates **observed bytes only**. `finish_typed` consumes the
Rust writer but moves its same writable `File` into `PublicFileBacking`;
it does not close/reopen or seal the underlying object. `PublicByteFile`
clones share that backing; the test mutation surface can still write
through an alias. Resident `FileLease` likewise clones registry custody
and can borrow its descriptor. A generated control changes the first
slab while the tail is being read: observed EOF can finish, but the next
lookup reread refuses before lending that slab.

The smallest reusable transition is a consuming handoff from a finished
writer and its exclusive write capability to an opaque read-only owner,
retaining the same backing custody and denying live local writer or
descriptor aliases. Proving no project-owned writer survives requires an
audited descriptor transition, not just removal of a Rust writer value.
A read-only descriptor alone cannot revoke an already open foreign writer
or writable mapping. A stable inode, matching hash or cooperative lock
cannot prove atomic exclusion. Any stronger EOF contract needs enforced
storage sealing or an independently justified exclusion boundary through
EOF and publication; this backing grants no such authority.

The fixture closes one complete tensor census. It leaves all-source EOF
publication, actual tied multiplication/selection, sponsor transfer and
trained admission open.

On macOS, Rust 1.85.1 passed all 19 generated tests at `ef80e656` (10
tied, 9 untied), including the eight observed EOF controls and the live
writer refusal:

```sh
RUST_MIN_STACK=8388608 CARGO_TARGET_DIR="$build_dir" \
  cargo test --locked -j 1 -p pllm-compiler --lib \
  replicated_decoder::source::compact_publisher::authenticated_read::tests:: \
  -- --test-threads=1
```

Cargo took 90.10 s including compilation; tests took 0.94 s. Swap used
stayed flat. Cargo and its supervisor exited before disposable build
cleanup; a post-cleanup process-table check confirmed retirement.

The joint physical-read sensitivity in `--qwen-4-plus-2-ledger` replaces
only the prior raw verification fixture debit. After the issue and extra
EOF SHA views it leaves **163,083,528,449** units for **16,010,369,536**
physical bytes, including raw reads, independent encoded EOF and both
tied-head uses. More than 10 whole units/byte cannot fit even before open
costs. At a target of 8 all-in amortized units/byte, **35,000,572,161**
units remain for other open terms. The target must cover attempts and
observations, SHA/comparison, loans and scratch; it is not a qualified
tariff. The 64 MiB accounting includes the **968,640-byte** digest table
inside the **1,584,064-byte** conservative payload union. Concurrent
scratch, retiring owners and their control overhead are incremental.
The **5,928,393,216-byte** raw/encoded disk extent per owner is separate.

### Generated row-span quote discriminator: no-go

Run `python3 -B examples/benchmarks/puma_i64le_row_span_quote.py`. The
prior lane quote omitted at least **288 driver + 160 field-referent
units/lane**. Over 471,941,120 lanes this adds **211,429,621,760** against
**170,988,052,737** available with free reads, a **40,441,569,023**
deficit. Removing the 401-unit per-lane row test helps: 532,552 ordered
frame∩row spans preserve 431,488 row closes. The modeled loop saves
187,844,153,892 units versus the same word loop with both omissions
restored. It still adds 130,479,856,664 to the old charged scanner partial.

Even with the iterator layout minimum, free split/close controls and the
full 401-unit credit, the row-span loop is **63,635,121,919** over the
illustrative 8-unit all-in read scenario. At the carried-forward
64-unit/byte verification comparison, physical read bytes alone cost
**1,024,663,650,304**, over the entire 1T cap. The separate unqualified
slot sensitivity inventories destinations, SHA views, typed slots,
identity/extent, scratch, loans and retirement allowances; it also fails
and cannot certify external-owner retirement or whole-owner memory.
The variant with 48-byte table entries and an additional encoded array
shell models 2,101,152 resident payload bytes before unpriced owners,
distinct from disk extent and the 64 MiB limit. These are logical
quotes, with no native timing, tariff qualification, or admission.

The generated 131×131 fixture compares the word and span loops, rejects
an underestimated quote by independent lane replay, and retains debits
on cancellation, pre-commit failure and final-lane refusal. The raw SHA
distinguishes signed zeros. Scanner-issued slab commitments feed an
independent physical full-plus-slab EOF; lookup and tied readout each
reread and borrow the verified 131,072 + 6,216 bytes. A later foreign
write remains possible; this check grants observed-byte custody only.

### Bounded raw receipt batching

**Decision: fewer attempts, still no fit.** Keep the `f3094461` scanner,
writers, ordered raw SHA, independent encoded full-plus-slab EOF, and
per-use encoded slab authentication. Change only the tensor-local raw
receipt traversal: choose the cheapest of 16, 32, 64 and 128 KiB before
I/O using the existing fixture expression `64B + 4096(N+1) + 4F` (bytes,
attempts, and full scratch window respectively). On ties keep the smaller
window. Never cross a tensor or pad the tail. The raw facade's shared
`MAX_CHUNK_BYTES` is 1 MiB; its retrying read loop still needs the receipt's
exact proposal and single-attempt guard. Batching changes retry and
cancellation granularity only in the sense that the largest single
authorized attempt is now 128 KiB. Cancellation is checked before and
after authorization, around each attempted window and at the terminal
boundary. A positive short result still refuses immediately and retains
prior work; it cannot authorize a suffix attempt. Raw and encoded scratch
do not overlap, so the largest modeled window remains 128 KiB. Python
fixture allocation does not prove Rust scratch, sponsor, or whole-owner
costs under the existing 64 MiB cap.

```sh
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1 python3 -B examples/benchmarks/puma_i64le_batched_raw.py
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1 python3 -B -m unittest discover -s tests \
  -p test_puma_i64le_batched_raw.py -v
```

Generated 1081×263 input crosses odd rows and leaves 23,100 raw bytes in the
batched tail and 46,200 encoded bytes in the final slab. The experiment
compares actual positional read bytes to independent canonical F32/Q18
references, checks exact read geometry and independently tallies cumulative
debits. Both arms read 7,960,484 bytes and reproduce the same private
ring64 reductions across lookup and readout. Raw calls fall **70 → 35**;
encoded calls remain **54**. The common fixture traversal debit falls
**511,633,664 → 511,555,840**. The separate refusal tests cover signed-zero,
equal-content backing alias, foreign root/directory/request/role/epoch,
wrong receipt order/key/shape, replay, incomplete EOF, short credit/read,
extent and late mutation, and cancellation after authorization or terminal
observation. They exercise generated custody and observed bytes; no
descriptor sealing, native contraction, or production handoff is shown.

Pinned 4+2 geometry selects 16 KiB for 169 tensors, 64 KiB for 48, and
128 KiB for 73. Raw attempts fall **120,717 → 17,548**.
The fixture raw debit saves **379,654,144** with the extra scratch included.
Applying the same event delta to `f3094461`'s *unqualified* slot sensitivity
removes four slots per avoided raw attempt (read, two observations, hash
update), charges the larger raw scratch at its existing payload and typed
shell rates, and still leaves **56,241,352,407** work unfunded. Under the
unchanged 64-unit/byte comparison, all authentication still visits
**16,010,369,536 physical bytes** and charges **1,024,663,650,304** for bytes
alone: **24,663,650,304** over the entire 1T cap, or **984,155,454,231** over
the conditional allowance after the carried scanner partial, before
physical-pass controls and other open costs. Batching cannot affect that
byte floor.

### Same-root traversal breakdown and checked lane cursor

**Decision: preserve all passes; pinned 4+2 still does not fit.**
`puma_i64le_checked_cursor.py` traces actual `pread`, `fstat`, streamed
and one-shot SHA inputs/finalizations, and backing and owner retirement
inside one generated traversal. For 1081×263, independent geometry
counts agree with the trace:

| Same root, batched raw | Attempts | Read bytes | SHA input bytes | SHA finalizations | Extent observations | Backings retired | Cumulative fixture debit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw receipt SHA | 35 | 1,137,212 | 1,137,212 | 1 | 70 | 1 | 73,060,096 |
| Physical encoded EOF, full + slab SHA | 18 | 2,274,424 | 4,548,848 | 19 | 2 | 0 | 219,225,344 |
| Tied lookup, fresh slab SHA | 18 | 2,274,424 | 2,274,424 | 18 | 36 | 0 | 365,390,592 |
| Tied readout, fresh slab SHA | 18 | 2,274,424 | 2,274,424 | 18 | 36 | 1 | 511,555,840 |

The debit splits into 509,470,976 byte units, 364,544 attempt units,
16,384 per-pass control units, and 1,703,936 scratch units. Hash and
retirement counts describe work inside the existing combined allowances;
they are not separate tariffs or a Rust cost bound. The single owner
retires once, before result publication. The generated tests reject empty
or duplicate manifest keys and require `tied` first. Close failure and
cancellation first seen during close leave the owner retired, preserve
its spent debit, and withhold the result. A mutation after lookup still
reads and hashes the changed slab, refuses readout, and retires.

The scanner arm replaces nested lane iterators with one checked index per
row/frame intersection. It keeps authenticated byte order, exact finite
and range gates, Q18 words, row statistics, scanner SHA and writes. The
modeled typed-lane source charges raw and output bounds checks separately,
including the terminal loop test and span entry. Its 560 independent
scalar success/refusal prefix checks cover row/frame seams; generated
tests additionally verify malformed geometry, bad lanes, cancellation,
writer refusal and one-unit underquote. On 1081×263 it visits 284,303
lanes over 1,150 intersections, matches the existing scanner and exact
Q18 reference, and cuts modeled scanner units from 524,753,312 to
517,425,949. The scanner diagnostic and the same-root traversal debit above
are separate measurements.

Applied only to the pinned eligible plain no-gamma/no-norm lane census,
the model saves **10,539,174,880** scanner units. The batched unqualified
slot sensitivity still lacks **45,702,177,527** units. The pinned reader
still visits **16,010,369,536** physical bytes and hashes **19,962,631,680**
input bytes. At 64 units/byte, reads alone exceed the entire work cap by
**24,663,650,304**, or exceed the conditional room after the carried
scanner partial and cursor savings by **973,616,279,351** before other
costs. The native facade has validation, progress, proposal and
descriptor-resolution control beyond the Python counts. Exact native
read/hash/retirement pricing, backing immutability and whole-owner
sponsorship remain open under the unchanged caps.

```sh
env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1 python3 -B examples/benchmarks/puma_i64le_checked_cursor.py
```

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
