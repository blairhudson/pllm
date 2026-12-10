# Exact low-residency LWE key-switch rows

Scope: replace storage for the fixed-base CGGI bootstrapping key's
**LWE key-switch table** in the separate OpenFHE selector control.
The forward CKKS switching key, BRK, CKKS keys, error distributions,
modulus ladder and ROSETTA endpoint stay as previously specified.
No backend or parameter set is qualified by this design.

## Shared boundary

Bind an immutable `RowSource` to `(schema, epoch, source_key_id,
target_key_id, N, n, qKS, radix, digit_extents)`. The client authenticates
the binding and backing commitment through the evaluation-key channel.
Once opened, it is immutable for an evaluation. `read_into(coordinate,
position, nonzero_digit, scratch[n+1])` supplies canonical mask words
and body, or fails. Scratch is caller-owned and reused. Identity and
geometry are checked before evaluation; lengths, bounds, and backing
integrity are checked before consuming rows. Short reads, stale epochs,
wrong descriptors or corruption abort the enclosing evaluation without
publishing a partial result. `RowSource` never receives a secret key.

For canonical input at `qKS`, visit coordinates in order and digits from
low to high, skipping digit zero. Start at `(0, b)` and subtract selected
rows modulo `qKS`. Keep the preceding modulus switch into `qKS` and
the following modulus switch unchanged, including their rounding.
Stored row `(i,j,d)` has phase `d * radix^j * s_source[i] + e_i,j,d`
under the target secret. Storage replacement must preserve each row's
body pairing and error. Exact parity means equal **ciphertext words**
for identical expanded rows and input, not bit-identical independent
key generation. No noise is refreshed during reads.

The pinned OpenFHE `lwe-pke.cpp::KeySwitch` references nested `GetElementsA/B`
vectors for every selected row. Its 32-bit flat path cannot hold `qKS=2^35`.
`BootstrapFunc` goes through sample extraction → modulus switch → key
switch → modulus switch for each floor/final PBS. There is no public
lazy-key hook. The smallest owned integration is a standalone
post-extraction switch: an independently implemented sampler writes one
canonical row at a time; evaluation material owns the read-only row
source; and the caller passes extracted ciphertext, source key identity
and that PBS call's output modulus. The stock engine remains an oracle
only. Do not patch, vendor, link it into the owned backend, or try to
shoehorn a packed table into a stock `RingGSWBTKey`.

At a usable selector entry point the owned CGGI accumulator/extraction
must call this edge after transposing the mask polynomial and extracting
coefficient zero under the bound ring secret. Stock `EvalSign` cannot
delegate that seam. The fixed-base path needs one shared epoch owner for
the BRK and row source, two extracted switches per floor at
`fmod = 2^25, 2^21, 2^17, 2^13`, and one final switch at `fmod=4096`.
Preserve the separate floor-to-floor modulus switches, LUT encodings
and sign convention. Keep the CKKS/LWE conversions and trust graph
independent of this substitution. The existing torus LWE/CMUX primitives
can check aligned rotation conventions; they do not provide odd-prime
CGGI accumulation or sampling. Qualify the owned prime-ring extraction
and its key/noise contract before wiring a genuine PBS.

## Price and decision

`N=2048`, `n=1305`, seven radix-32 digits, all 31 nonzero values reachable:
444,416 rows and at most 14,336 reads per switch. Native row = 10,448 B.
An exactly uniform mask reads 13,888 rows on average; the worst-case count
sets the budget. Figures below are derived, not measured performance.

| Representation | Retained payload per epoch | Generation peak and online cost |
| --- | ---: | --- |
| Existing dense | 4,643,258,368 B (4.32 GiB) | Builds nested rows in RAM; selected payload ≤142.84 MiB/switch |
| Immutable expanded file, buffered row reads | Same 4.32 GiB on disk | Write one row/chunk at a time, no dense RAM copy; 16 KiB row/verification scratch rounded up to 64 KiB for bounded buffers, plus kernel cache. ≤14,336 row reads and ≤142.84 MiB copied/switch; ≤448 MiB page touches at 16 KiB/page if each read spans two cold pages, before filesystem readahead. |
| Seeded masks, packed bodies | 1,944,320 B (1.85 MiB) plus a 32 B seed and descriptor | Construct one row at a time, fill the packed body backing directly, plus one mask and source/target secret vectors. At most 18,708,480 reconstructed words/switch. For SHAKE256 emitting consecutive 35-bit words: 42 rate blocks/row, 602,112 permutations/switch and 18,665,472 at generation, before mask/secret products or downstream PBS. A simpler 64-bit-word path retains 3.39 MiB of bodies and needs 77 rate blocks/row when using the low 35 bits of successive 64-bit words. |

Four nine-PBS signs imply up to 5.02 GiB of expanded row bytes per
denominator, or 15.75 GiB of cold page touches before readahead. This is
local storage traffic, not network traffic. No mmap: mapping can
fault the entire backing into process RSS. Buffered reads bound
application scratch but **do not** bound kernel page cache or dirty
writeback pages. A no-cache/direct-I/O mode needs platform-specific
verification; otherwise charge up to the entire 4.32 GiB as additional
host pressure, with headroom reserved for both clean cache and dirty
pages. Packing each file row into 5,714 bytes cuts the backing to
2.36 GiB and selected bytes to 78.12 MiB/switch, with the same
two-page worst case and an unpack step. A bounded write queue,
synchronized staging and no second copy
are necessary during generation, but do not establish the kernel cap.
Keep the authenticated file handle pinned (no reopen by pathname);
one authenticated fixed-size record per row or authenticated chunks
must bind epoch, coordinates and contents. Authentication metadata and
chunk read amplification are additional to this baseline. Accesses
depend on the public-to-evaluator LWE mask; do not expose that trace to
untrusted co-tenants. Keep backing lifetime, permissions, and deletion
under the evaluation-key owner. Generation and transfer must avoid
making a second whole file or populating a whole-file page cache.

**Implement immutable expanded rows first:** the storage change preserves
every sampled STD128 row. Seeded masks remain research-only pending
independent cryptographic review. The hypothetical seeded design starts
with one independently random 256-bit public
seed per table/epoch; independently seeded records would retain 16.95 MiB
including bodies. Use a versioned, length-framed SHAKE256 domain binding
the manifest and `(i,j,d)`. Separate this domain and seed from secret
generation and from independent Gaussian error sampling. Never reuse
an expansion input across distinct bodies, roles or epochs. Mask expansion
is random-access and reads need only one reusable mask buffer. Define
an LSB-first bitstream from SHAKE output bytes; consume 35 bits per
word and discard trailing per-row bits. Pack bodies in coordinate,
position, digit order using the same bit order, with no intermediate
word-sized body backing.
Because `qKS=2^35`, truncation from ideal uniform words has no bias.
Odd moduli need rejection sampling or another proved unbiased expansion
with an explicit failure/work contract; low-bit truncation does not
generalize.

STD128 is the pinned OpenFHE **parameter profile**. Dense immutable
streaming can consume identical sampled rows, preserving distribution
and arithmetic. Seeding retains the dimensions, modulus, secret/error
choices, and arithmetic, but replaces independent uniform rows with a
deterministic derivation from a public seed. This needs a seeded-LWE
argument for the disclosed seed and the whole related-key graph; ordinary
secret-key PRG indistinguishability does not establish the joint
distribution once the seed is public. The source audit does not grant a
128-bit security or failure-probability claim for that change.

Client generates bodies using its own secrets; evaluator gets only
authenticated seed/bodies and other evaluation material. Never derive
noise from retained seed or publish a mask seed with entropy reused for
secret generation. Bind the generation transcript's public descriptor
to key directions and fresh epoch, retire incomplete backings, and
avoid a second body copy at publication. Authentication and key lifetime
are separate from ciphertext noise accounting. Existing client-only
terminal decryption and trust assumptions remain.

Replacing the 4.32 GiB row payload in the
[8.57 GiB quote](../../benchmarks/native/openfhe_rosetta/README.md) with bodies and 1 MiB
extra provisioning yields approximately **4.25 GiB**, **5.31 GiB with
25% margin** (selector probe only). The original scratch rows are
retained in this estimate. Peak generation/transfer for separate
processes needs a new audit: while the client holds its secrets,
stream into one evaluator backing and charge both processes, outstanding
buffers and any duplicate BRK/CKKS keys explicitly. Neither estimate
includes Qwen, oracle, driver, transfer overhead, or actual headroom.
8 GiB trained aggregate RSS cap, launch/ongoing headroom and zero-swap
checks still apply. No trained admission follows from the arithmetic.

[`benchmarks/research/lwe_key_switch_rows.py`](../../benchmarks/research/lwe_key_switch_rows.py)
defines a checkpoint-free source control with public deterministic masks
and bit-packed literal row bodies. It covers all 32³ input masks at modulus 32,
including skipped zeros and the partial top digit, compares ciphertext
words against independent dense indexing/sums, and rejects a short row.
The control does not generate encrypted material or claim native parity.

### Immutable packed backing implementation

[`lwe_packed_rows.py`](../../benchmarks/research/lwe_packed_rows.py)
implements a bounded Python reference for the expanded-file path. It
accepts canonical `a...,b` rows from an iterator, consumes them in pinned
serial coordinate/digit/position order and stores each in a fixed-width
LSB-first record. Records round up to a whole byte; unused high bits
are zero. The fixed little-endian 112-byte `PLLMKSR1` header binds schema,
epoch, 32-byte source and target IDs, dimensions, modulus and radix.
Digit extents and checked offsets derive from the header geometry. A
trusted manifest supplies the expected binding and one SHA-256 digest
per row over `header || ordinal_u64_le || record`. Digests are held
apart from the file to prevent rewriting a row together with its
authenticator. A separate role deployment would authenticate this
manifest through its existing key channel; the Python control uses a
trusted in-process manifest.

The publisher creates a private temporary file, writes sequentially
without a dense backing or Python buffered writer, closes the writer,
pins one read-only descriptor, and unlinks the file before evaluation.
Reads use bounded `pread`; file identity never depends on reopening by
path. Each row is length- and digest-checked before use. Corruption
after a valid earlier row leaves only local scratch; no result is
published. Descriptor validation rejects writable files, wrong length
or header, wrong epoch/keys/geometry, and oversized layouts before use.
The owner retires the accessor when the descriptor's scope ends.

Pinned-profile quote for this layout:

- File: **2,539,393,136 bytes** including header, with **14,221,312 bytes**
  of in-memory digest directory. At publication the mutable builder and
  immutable directory can overlap: charge **28,442,624 bytes** once,
  plus current/next rows, packing, hash state, read and accumulators.
  No dense or second file backing is assumed. The earlier scratch quote
  remains and a further 1 MiB is provisioned for these row buffers and
  metadata (native plan; Python object RSS is unqualified).
- Selector process provision after replacement: **4.27 GiB**, or
  **5.34 GiB with 25% margin**, before model or separate roles. This
  sums worst generation directory overlap and evaluation provisions.
- Buffered I/O admits up to **2.365 GiB** of additional host file/dirty
  cache. The same file passes directly from writer to reader, so those
  are the same pages, with no credit for eviction, no second staging
  file, and no claim about filesystem ancillary/kernel allocations.
  Combined planning subtotal with margin on both is **8.30 GiB host
  pressure**, separate from process RSS. A split client/provider
  transfer must charge concurrent source/destination cache (up to
  4.73 GiB extra for these two files alone), both process peaks, and
  queued buffers unless measured/proven otherwise. The 8 GiB trained
  RSS cap and independent host headroom/pressure limits remain.
- Genuine generation writes 444,416 records (~2.365 GiB), samples
  579,962,880 independent mask words and 444,416 errors, and computes
  one mask/secret product per mask word. Charge one SHA-256 digest per
  record plus 14.22 MB of digest output; measure generation wall time
  with sampler, hashing and filesystem writeback. The toy sampler is
  not a timing proxy or a sampler-distribution claim.
- Buffered evaluation reads/hashes up to 81,915,904 B per switch:
  **2.75 GiB** per four-sign denominator, or **2.06 GiB** with the
  padding sign omitted. At two 16-KiB pages per random read, the
  corresponding cold-touch upper estimates are **15.75 GiB** and
  **11.81 GiB** before readahead. These are accesses, not simultaneously
  retained cache, device bytes or a bandwidth measurement. Measure
  cold and warm device traffic and both roles' peaks by phase.
- Retained non-table payload includes ~326.25 MiB BRK, 64 MiB CGGI
  monomials, 1566 MiB CKKS evaluation keys and ~32 MiB for the two
  conversion directions/intermediate context. Budget each live copy,
  plus the 128 MiB tables/metadata, 128 MiB generation scratch,
  1856 MiB evaluation scratch, and 192 MiB runtime/allocator provisions.
  No phase-retirement credit without measured counts, reload I/O and
  evidence that last owners and buffers have retired.

### Native evidence and rounding contract

Native control at `8c75cb48` (OpenFHE pin `b59e1f291965f14fbee5172cd83a20f5b856204f`)
passed all 659 dense/packed/integer full-switch cases at `qKS=2^35`;
the native intermediate contained words above 32 bits. `--short-row`
exited 1 with `short packed row read` and zero stdout bytes. See
the [native probe](../../benchmarks/native/openfhe_rosetta/README.md#exact-data-row-switch-control)
for timings and scope. The C++ control packs into memory; exhaustive
small-mask and file-integrity tests exercise the separate owned Python
accessor.

Use `pinned-binary64` for compatibility: convert each canonical
coefficient and modulus to binary64; multiply, divide, add `0.5`, then
floor and reduce modulo the target. Keep that operation order and
rounding at both edges; no reassociation, contraction or whole-phase
rounding. `exact-half-up` is an independent integer oracle and
separately named numerical variant. At the native witness
`9007199254964224` under the 54-bit prime, exact emits `17179869184`,
where pinned binary64 emits `17179869185`. That selects different rows
and changes final words from `[1,1575,235]` to `[1,1183,2175]`. Equal
ciphertext words near this boundary require reproducing binary64,
not choosing more accurate rounding. Neither behavior implements
ROSETTA's whole-phase RNE.

### Generated extraction and sampled-row local ingress

Run `python -m benchmarks.research.lwe_sampled_row_switch` from the repo
root; add `--rounding exact-half-up` for the independent rounding variant.
The client constructs a degree-four coefficient-domain RLWE ciphertext
`b = a*s + m` over the 54-bit prime with a schoolbook negacyclic product.
It streams 868 sampled switch rows (uniform masks, bounded toy errors)
through the existing packed writer. After closing the writer, it opens
one read-only descriptor and unlinks the path. A separate exec'd evaluator
gets that descriptor, a 137-byte request (key IDs, epoch, rounding ID,
both polynomials), and 27,776 digest bytes over one private pipe. It
checks exact frame size, mode, descriptor, canonical coefficients and
selected row digests. A late corrupted selected row aborts with empty
stdout, as do invalid mode, trailing input and noncanonical coefficients.

The evaluator extracts `(a[0], -a[N-1], …, -a[1], b[0])` then passes it
directly to the same packed switch, returning a single 24-byte terminal
ciphertext on success. Only the client uses the target secret, once, to
compare the decoded value to the generated constant coefficient. Public
generated regressions separately check the exact extracted phase
against the schoolbook product; the live evaluator does not open it.

**Reuse audit.** The Python coefficient-extraction experiment now shares
its constant-extraction arithmetic with this fixture. Rust already
owns a bounded extraction kernel in `crates/pllm-core/src/coefficient_extraction.rs`;
its `(b,a)` packing and additive phase relation require an explicit
convention mapping before reuse with a `b−a·s` switch. The nearby
`coefficient_torus_conversion.rs` and `torus_cmux.rs` cover torus
conversion and aligned rotation, not prime-ring CGGI. Reuse the packed
writer and toy sampler for this control. The Rust `torus_lwe.rs` sampler
has fixed binary secrets, a different modulus, gadget and bounded errors;
it supplies no STD128 ternary/Gaussian sampler contract.

### Generated prime-ring accumulator control

Run `python -m benchmarks.research.lwe_sampled_row_switch --blind-rotation`
with either rounding variant. Reuse degree-four prime polynomials and
the same extraction, manifest, bounded socket-free pipe and packed switch.
The Rust torus CMUX already demonstrates the `f + ExtProduct(t−f, bit)`
contract with fixed caller budgets; its wrapping `u64` arithmetic and
eight radix-256 digits do not apply at the 54-bit prime. The packed
switch layout handles scalar LWE rows under `2^35`, not ring-GSW material.
The toy ring path uses the existing schoolbook product, shared with
generation, and exact seven low radix-256 digits of canonical
prime residues; ring-GSW rows fit in a fixed-size private ingress frame.

The client encrypts a four-entry LUT polynomial and prepares two selectors
with row phases `−bit · s · 256^d` for the mask component and
`bit · 256^d` for the body component under the same ring key `s`.
For an already aligned toy LWE mask and body `(a,b)` on the eight-position
grid, the evaluator rotates both accumulator components by `X^(-b)`,
then applies two encrypted CMUXes for `X^(a_i)` to obtain
`X^(-(b−<a,bit>))`. It then extracts coefficient zero and calls the same
packed switch. No intermediate ciphertext is returned. The live client
decrypts only its 24-byte terminal reply and checks the signed LUT
extension. A separate public-key-fixture test checks all four selector
patterns and all eight phases at three masks (96 cases), comparing the
full resulting phase polynomial to an independent diagonal product and
clear extended LUT. The test keys and intermediate phase checks belong
to that public test only.

The rotation request adds 1,795 bytes (three grid words, 224 64-bit key
words), for 29,708 bytes including the original header and row digests.
Each request uses two fixed CMUXes with 896 schoolbook product terms in
total. No variable allocation from peer-declared geometry. Off-grid words
and noncanonical key coefficients refuse with empty stdout, as do the
existing extraction/switch failures.

**Limits.** Degree four, two binary selectors, ±1 ring key coefficients,
independent uniform ring masks, and noiseless LUT and ring-GSW rows:
this is correctness algebra, not secure LWE/RLWE sampling. The packed
LWE rows still use toy uniform `{-1,0,1}` error. The control does not
hide a non-aligned phase or supply real CGGI: it leaves qualified
ternary/Gaussian sampling and BRK noise, production ring products,
modulus/grid conversion, the floor/final PBS schedule, and authenticated
role/key lifecycle unimplemented. ROSETTA's whole-phase index correction
and trained qualification remain separate.

### Off-grid input and bounded noisy fixture

Run the same experiment with `--off-grid` and either rounding variant.
The client makes a canonical LWE `(a_0,a_1,b)` at the 54-bit prime `Q`,
with binary secret `s`. Its phase is a grid center encoded to the
nearest source integer, plus an integer error in `[-1,1]`. Mask words
are generated near grid points, with symmetric jitter up to
`floor(Q/(32·8))`. That construction is fixture data, not uniform
or secure LWE sampling. The ciphertext frame grows by 21 bytes to
29,729 bytes; the ring key and switch backing sizes stay the same.

For grid size `g=8`, the evaluator rounds each canonical word by
the selected `pinned-binary64` or `exact-half-up` policy to `r(x)`.
In integer numerator units, let `d(x)` be the centered representative
of `g·x−Q·r(x)` modulo `g·Q`. The fixed declared input phase radius
is `B=g/2+g·1=12` numerator units. With `|s_i|≤1`, the displacement
from the intended grid center is bounded by
`B+|d(b)|+|d(a_0)|+|d(a_1)|`. Admit only when twice this sum is strictly
less than `Q`; otherwise abort before blind rotation, with no output.
This costs three rounds, three centered residuals and one strict
comparison. It guarantees segment preservation **conditional on**
the client's fixed input-phase promise; a ciphertext-only evaluator
cannot validate that promise or identify the intended cell. No
phase, secret, expected result or claimed per-request margin is sent.
This selects coefficientwise rounding on admitted inputs and does not
implement encrypted whole-phase rounding on arbitrary inputs.

At `x=1125899906837760`, just below the positive half-cell at `Q/16`,
raw binary64 gives 1 and exact half-up 0. Both refuse that request:
neither raw rounding result discharges the fixed phase-radius promise.
The tests exercise both sides of the strict margin and canonical
wrap, with a separate rational oracle for signed distances to both
edges using public test secrets.

The input accumulator and each ring-GSW row add independently sampled
uniform `{-1,0,1}` coefficient errors. Since negacyclic monomials
preserve the coefficient infinity norm, each CMUX adds at most
`2·7·4·255` error from its digit products; two CMUXes plus the starting
error give **28,561** source units. This is a deterministic bound, not
a tail probability. With at most one target-unit error per coefficient
per modulus switch, the terminal bound before decoding is
`(28561+1)·4096/Q + ((4+1)+4·7)·4096/2^35 + (2+1) < 4`
target units, including LUT encoding and selected switch-row noise.
The live client checks this bound and the decoded segment from its
sole terminal opening. These toy errors, biased input construction,
small keys and trusted local ingress do not qualify CGGI or STD128.

### Pinned-scale bridge: one CGGI external product

**Validated single product.** The adapter at `b1a7152d` implements one
64-bit external product in PLLM Rust at the
[pinned OpenFHE profile][openfhe-profile]:
`Q=18014398509404161`, `N=2048`, `G=2^18`, three gadget digits,
`q=2N=4096`, index dimension 1305, and switch modulus `2^35`.
Use one encrypted indicator matrix (one half of a BRK entry, four rows
of two polynomials), one already encrypted accumulator, and no LWE
switching key. One row alone would miss interleaving and carry behavior;
the four-row product costs 128 KiB of fixture data and tests both.
No `BTKeyGen`, full rotation, trained input, or upstream runtime dependency.
The [standalone lock and reproduction commands][native-cggi] landed in
`e070e48d`. `Cargo.lock` SHA-256 is
`2541bb32ff2fb0c170e88dd0af0fb6a3431b4a4b6d2399224b66cc6f17f5c5b1`.
Rust 1.85.1 offline resolution followed by the locked release `-j1`
build passed. Python matched all 4,096 coefficients against schoolbook
before the terminal minus-phase check. A one-byte short frame, a one-byte
trailing frame and a noncanonical final word each exited 1 with zero
stdout bytes. Local Darwin `time -l` results: build 48.64 s / 820.80 MiB
max RSS; native product 0.25 s / 5.86 MiB; Python oracle 2.28 s /
25.59 MiB. These are command-level observations; the count of swaps
was zero for each command, not a host swap measurement.

| Boundary | Changes from `1037848b` |
|---|---|
| Decomposition | Pinned `rgsw-acc-common.h` uses balanced excess-H digits, centers with the literal `x < (Q >> 1)` test, drops digit zero, interleaves mask/body at weights `G,G²`, and leaves the top window unmasked to keep carry. In particular `x=(Q>>1)-1` can produce top digit `+G/2`; masking it would change sign. The toy uses all seven unsigned radix-256 digits and exact reconstruction. |
| Update | Pinned `rgsw-acc-cggi.cpp` decomposes the current accumulator once per LWE coefficient, then adds `Ext(D(C),K+)·(X^u−1) + Ext(D(C),K−)·(X^(−u)−1)` to it. `K+`, `K−` encode `[s_i=+1]`, `[s_i=−1]`, and `u=(-a_i mod q)·(2N/q)`. The toy decomposes a rotated difference for one binary CMUX. Dropping the low digit means moving the monomial inside decomposition need not preserve words. Pinned `BootstrapFuncCore` builds `(0,m)` with `m[j·(2N/q)]=floor(Q/fmod)·f(b−j)`; the toy uses an existing encrypted LUT with the opposite polynomial orientation. A later encrypted accumulator must bind orientation explicitly: for `P[j]=f(-j)` on the full grid, multiply both encrypted components by `X^b` before the mask loop. |
| Extraction | Same exact constant-coefficient identity after inverse NTT: `(a₀,−aₙ₋₁,…,−a₁; b₀)` under the original ring-secret vector, phase `b₀−〈a_ext,s〉`. Pinned `BootstrapFunc` transposes the mask before converting to coefficients; this does not transpose or replace the secret. Its full return is `Q→2^35`, dense switch to dimension 1305, then `→fmod`; the toy returns two mask words at 4096. Keep pinned binary64 at those switches for compatibility and exact half-up separately labeled. Neither switch is needed to prove external-product parity. |
| Sampling | Pinned index and ring keys are uniform ternary. Each BRK row uses an independent uniform mask over `Q` and discrete Gaussian coefficient error (`σ=3.19` configured); the gadget is added to the mask on even rows and body on odd rows, with the unshifted mask used for `a·s`. Pinned switch rows independently use uniform masks and configured Gaussian errors at `2^35`. The toy uses binary index bits, ±1 ring secret, bounded uniform integer errors and grid-biased LWE masks. The parity fixture uses public deterministic vectors and prescribed signed errors; sampling, tails, RNG, and key lifecycle need separate qualification. |

**Reuse and ingress.** `crates/pllm-core/src/coefficient_ntt.rs` already has
`CoefficientRing`/`NegacyclicNtt` geometry validation, caller-owned
forward/inverse buffers and pointwise operations. Use natural-order
evaluation internally (`ψ=1825344359057201`, with `ψ^2048=-1 mod Q`),
and canonical coefficient words for interchange; do not assume upstream
root choice or slot ordering matches. The backend does not supply signed
decomposition, CGGI key generation, or a machine constant-time claim.
Reuse `coefficient_extraction::extract` with its `[body,mask]` input and
body-first output when checking the terminal constant. Its existing
public relation check uses `b+〈a,s〉`; use an independent **minus-phase**
oracle for CGGI. `coefficient_repacking::extract_lwe` is fixed to degree
4096 and is not the bridge.

Reuse the bounded positional-read and sealed-owner mechanics in
`crates/pllm-core/src/public_file.rs`; `FixedFile::read_bytes` shows the
64-KiB capped caller-buffer contract, but its coefficient/statistics
schema is unnecessary. Keep `lwe_packed_rows.py`'s exact length,
descriptor/epoch binding, per-row digest and fail-before-publication
rules, without reusing its scalar bit packing. Read one 32-KiB polynomial
pair at a time into a reusable buffer. Bind degree, prime, gadget,
coefficient domain, key/epoch, selector polarity and row order;
verify row digest and canonical words before use. Digest must come from
trusted fixture ingress; a self-declared digest cannot authenticate a
peer or key. Short and late-corrupt rows must return no ciphertext.

**Budget and oracle.** Per product: 4 digit forwards, 8 key-polynomial
forwards (streamed coefficient input), 2 result inverses, and 8 pointwise
products of length 2048. With the current PLLM NTT quote this is
157,696 butterflies and 393,216 modular multiplies including pointwise
products, plus pointwise sums and `4N` emitted digits. One serial
buffer schedule quotes **256 KiB** aggregate kernel buffers: 32 KiB input,
64 KiB digits, 32 KiB row bytes, 64 KiB for decoded polynomial, digit
spectrum, row spectrum and product, 32 KiB running sums, 32 KiB output.
This excludes reader metadata, file cache, setup, independent oracle
and process/runtime RSS; retire product scratch before optional extraction.
Measure these separately in any later native run.

Use a public fixture with centering endpoints, low-digit ties, a top
carry, signed errors and dense polynomials. Reference digits come from
signed Euclidean remainders and an unmasked top quotient, not the biased
bit-window path. Compute both coefficient outputs by independent
negacyclic schoolbook convolution (8 products, 33,554,432 terms with
reduction at each accumulation); require equality at every coefficient
before any decode. Also check constant extraction against a direct
negacyclic diagonal and expected **approximate** product phase:
`bit·(round_G(b)−round_G(a)·s)+Σ D_i·e_i` at `Q`, where `round_G`
retains the weighted high digits. Do not compare against exact
`bit·(b−a·s)` with the dropped digit erased from the error budget.
Runtime evaluator takes ciphertext and row material only; test-secret
arithmetic is in the separate public reference or at client terminal check.
A later single-index ternary update can add the second 128-KiB matrix
and test both `X^±u−1` branches; keep it outside this first parity gate.

**Source of a real window.** Admit only from a reviewed public numeric
contract bound to the input encoding, key parameters, gain, scale,
rescale/conversion schedule and public LUT edges. Carry forward a
uniform upstream CKKS/encoding error bound, qualified sampling tails,
key-switch and component-rounding bounds (or a reviewed protected
whole-phase correction), and a request-wide failure budget. The
off-grid fixture's public residual sum uses only ciphertext words
but is conditional on its client phase-radius promise. Unconstrained
coefficient rounding at ternary dimension 1305 has a worst-case
653-cell bound using half-up, before upstream error; it cannot give a
uniform sub-half-cell window. For the selector probe, account for the
pinned nominal threshold offset separately from noise; when exact
segment identity is unnecessary, bound the reciprocal discrepancy
through the entire ambiguity window using the public secant slopes.
Calibration on public synthetic inputs can check the bounds but
cannot establish a guarantee for private inputs. For exact selection
and floor, use the [ROSETTA encoded-grid margins][rosetta-window]
and require protected HomComp/whole-phase correction under those
bounds. Continuous private inputs can lie arbitrarily close to an
edge; no public range bound alone can certify per-row distance.
Do not reveal a denominator, segment, distance, or secret-dependent
refusal to the evaluator. Without a uniform guarantee or a reviewed
protected boundary, exact live admission remains blocked.

### Next gate: two signed updates, extraction, and packed switch

**Generated fixture only.** Keep `N`, `Q`, `G`, the two retained digit
powers, `q=4096`, and `qKS=2^35`. Use a two-coordinate index secret
`(+1, −1)`, with public shift inputs `u=1, N+3` (`a=−u mod q`) and a
nonzero public body. This is the smallest chain with a live positive
branch and a live negative branch at distinct updates. Each coordinate
has two encrypted indicator matrices; construct and consume both
branches, even for an indicator of zero. Use prescribed nonzero signed
row errors on both polarities, including zero indicators, so dropping
an inactive branch changes coefficients. Use dense deterministic public
mask/body words, including the existing edge cases, and a public fixture
secret. Reuse the single-product row construction for bits 0 and 1.
Only two coordinates of the rotation and the source geometry of the
switch are exercised; output dimension and switch radix are deliberately
reduced. This is not a full bootstrap, sampler, or live LUT admission test.

1. Initialize the encrypted accumulator as `X^b·C`, where the
   plaintext of `C` has coefficient `j` equal to the anti-periodic
   fixture table at `−j`. Bind this convention and validate separate
   body/mask ordering at the boundary.
2. For each coordinate, take the four interleaved digit transforms from
   its **current** accumulator and retain them across both branches.
   Stream the four `+` rows, then the four `−` rows. Accumulate products
   for one branch in two spectra, inverse them into recycled buffers,
   and add the coefficient-domain signed monomial difference to the
   accumulator in place. The second branch still uses the pre-update
   digit spectra. Implement `X^u−1` and `X^(−u)−1` by signed scatter
   modulo `2N`; `N+3` and its inverse exercise negacyclic wrap.
3. Retire ring scratch before extracting `(a₀,−aₙ₋₁,…,−a₁;b₀)`.
   Bind the 2,049-word canonical sample at `Q` to the same ring key/epoch
   as the switch source. Pass it privately to the existing
   `switch_extracted` with `PackedRows`, using `Q→2^35→4096`.
   Fixture switch geometry is `(2048, 2, 2^35, base=2)` to keep a
   complete image small; use the existing row writer with uniform
   fixture masks and prescribed signed errors, one row at a time.
   Pinned binary64 is the compatibility arm; exact half-up, if run,
   is a separate arm with independently derived expected words.

**Oracle and refusal.** Run the reference separately on the public
fixture. At each update, compare both coefficient polynomials against
Euclidean decomposition, schoolbook external products and an independent
destination-index rotation formula; a final-only check can miss
compensating errors. Intermediate comparisons are test-only assertions
on internal ciphertext, with no intermediate decryptions or output.
Check every extracted word and compare its constant minus-phase equation
with a direct ring diagonal in the reference. Derive selected switch
rows from independent digit quotients and deterministic fixture
coordinates; compare all three returned words before the single client
terminal opening. The expected phase includes dropped-digit truncation,
both branches' row errors, key-switch errors and both componentwise
modulus switches; an ideal unrounded LUT value is not the oracle.

Validate exact file geometry, canonical words and tags from a trusted
fixture channel before using each row. Bind ring, key/epoch, coordinate,
polarity, component, gadget power and ordinal; use a pinned read-only
descriptor. Assert nonzero exit and empty result stdout for swapped
branches/rows, short or late-corrupt rotation rows, invalid extraction
geometry, and a corrupt final selected switch row. A valid ring result
must stay private until the switch completes; no partial branch,
accumulator, or extraction frame goes to result stdout.

**Two-update budget (derived, not measured).** Sixteen 32-KiB rotation
rows = **512 KiB** logical payload read; 512 B trusted row tags,
excluding descriptor/header. Rotation uses 48 NTTs (40 forward, eight
inverse), 540,672 butterflies, 1,359,872 modular multiplies including
pointwise products, and separately counted sums/monomial updates. The
oracle's 32 schoolbook products cost 134,217,728 signed terms.
Rotation peak numeric buffers: **208 KiB**, from 32 KiB accumulator,
64 KiB retained digit spectra, 32 KiB encoded row, 48 KiB working
polynomials (decode, row spectrum, product), and 32 KiB running sums.
Reuse decode/product for the two inverse outputs; no second accumulator.

The switch image contains 71,680 packed rows × 14 B = 1,003,520 B,
plus the existing 112 B header; selected row reads are at most that
payload, with exact reads depending on the converted mask popcount.
Whole-chain logical row reads are at most **1,527,808 B**, excluding
headers, authentication metadata and file-cache amplification.
The switch manifest holds **2,293,760 B** of tags. Budget three
16,392 B sample-width payloads (wire, decoded and converted), a 14 B
packed row, and three-word decoded rows and accumulators. That is about
**2.24 MiB** of switch-phase logical payload before Python objects and
metadata; keep the manifest out of the ring phase, or charge its full
overlap. Generation has **4,587,520 B** of tag payload at
`bytearray→bytes` finalization, plus one generated row and key material.
Process RSS, Python objects, checker scratch, simultaneous roles and
file-cache residency are separate charges; budget up to both files
resident in cache until measured. Figures above do not change the
single-product measurements or trained admission. The
[native evidence][native-cggi] now records both passing arms at `9e3aecc3`.
The reduced switch uses a two-word target mask, radix 2 and 14-byte rows;
its observed 35,964 reads and command RSS do not extrapolate to STD128.

### Pinned full-stream cost and bridge

This estimates the fixed-base STD128 **selector** path at OpenFHE v1.6.1
(`b59e1f2`); it is not the paper's odd-prime HomComp/floor graph. Keep
`n=1305`, `N=2048`, `Q=18014398509404161`, rotation grid 4096, gadget
`2^18`, switch basis `qKS=2^35`, and switch radix 32. Stream expanded
64-bit coefficient-domain rotation rows in coordinate, polarity, power,
lane order. Diagnostic snapshots are unnecessary. The evaluator uses
the same pre-update digit spectra for both branches, then applies the
signed monomial differences in coefficient space; it needs no resident
`X^j-1` or preconditioned monomial table. This schedule recomputes row
NTTs each pass. A spectral backing would keep the same byte widths but
requires separate format/root parity before taking credit for fewer NTTs.

| Cost | Full pinned logical bound |
|---|---:|
| Rotation image and reads per PBS, including both polarities even at zero offsets | `1305 × 2 × 4 = 10,440` rows × 32,768 B = **342,097,920 B** |
| Packed switch image | 444,416 rows × 5,714 B + 112 B header = **2,539,393,136 B** |
| Selected packed reads per PBS | ≤14,336 rows / **81,915,904 B** |
| Row manifests, once per epoch | 334,080 B rotation + 14,221,312 B switch = **14,555,392 B** of tags |
| Rotation arithmetic per PBS with coefficient rows | **31,320 NTTs** (4 digit forwards, 16 row forwards, 4 inverses per coordinate); 20,880 pointwise products and at most 20,880 pointwise adds |
| Both streams, per PBS / nine-PBS sign | ≤**424,013,824 B / 3,816,124,416 B** |
| Both streams, per selector row | ≤**15,264,497,664 B** for four signs; **11,448,373,248 B** for three if padding is proved dead |

These are application read bytes with repeated scans, not disk bandwidth
or latency. Local generation writes one copy of each image and manifest
(**2.697 GiB** total payload, before a small rotation header and filesystem
metadata). Use one pinned descriptor per image, no `mmap`, no mirrors or
payload-sized serialization/transfer buffers. Rotation reads are sequential;
packed reads are selected by digit. With 16 KiB cold pages, the rotation
payload spans 326.25 MiB of pages and packed reads can touch up to 448 MiB
per PBS before readahead/reuse. For host residency charge both whole images
and manifests (2.697 GiB) once; do not count that as process RSS or assume
it is reclaimed between phases. Cross-host publication needs a separate
wire and second-host cache quote.

**Live owners.** Client generates rotation rows serially with a uniform
mask, pinned Gaussian error, ring-secret product and the correct retained
gadget lane. Convert the current generated spectral row back to canonical
coefficient form before writing. Budget eight degree-2048 u64 polynomial
slots (128 KiB) for the secret and its spectrum, row mask/body, ungadgeted
mask spectrum, error and transform scratch, plus a 32 KiB encoded row
and 16 KiB for the small LWE secret and sampling vectors. This is a
buffer cap for a direct row sink, not an estimate for the stock
`RGSWEncrypt`/`BTKeyGen` object graph. For packed generation budget 64 KiB
for the two secret vectors, a generated target mask and its packed row,
hash/frame and arithmetic scratch. Preserve pinned key-switch sampler
order and do not retain a dense key. Stream manifests to their owned
artifacts or charge the existing builder's two tag copies: 27.125 MiB
at packed finalization, plus 0.319 MiB if a rotation tag copy overlaps.
Build packed first, retire writable handles and producer tag owners
before evaluator import, and do not run evaluation concurrently with
generation. Client still owns both secret types and CKKS private
material during evaluation; they never cross to the evaluator.

Evaluator: budget 208 KiB of rotation vectors and one 10,448 B grid
sample; the reused NTT stores stage roots, not degree-sized tables.
After rotation, release those buffers before switching. Allow 128 KiB
for extracted/converted masks (two 16,392 B samples), output and
accumulator (two 10,448 B samples), one 5,714 B row, its decoded words,
and bounded framing and scratch. Permit one immutable manifest copy
per backing (13.881 MiB combined), and use bounded role transfer
without extra whole-manifest copies. Budget **29 MiB** for the largest
stream-stage payload across this schedule, including tag finalization,
both phase-buffer allowances, and a small frame allowance. This
excludes CKKS and process/runtime overhead; it is a planned owner
cap, not measured RSS.

For comparison only, keep the prior [CKKS/runtime provisions][openfhe-profile]
unchanged (3,954 MiB including CKKS keys, transients and 128 MiB
generation scratch), substitute 29 MiB for streamed owners instead
of dense CGGI/monomial owners, and add 25%: **4.86 GiB** process
provision, **7.56 GiB** host pressure with both files/manifests cached,
before extra split-role baselines, Qwen, or an oracle. Do not take
credit for retiring CKKS owners or count separate provider context
memory as covered. The measured 33.19 MiB positive command used reduced
packing, public generated rows and no CKKS; it does not validate these
pinned bounds or satisfy trained admission.

**Same-parameter path and next gate.** In
`ckksrns-schemeswitching.cpp::EvalCKKStoFHEW`, homomorphic
slots-to-coefficients and reduction precede the intermediate-modulus
switch and key switch to the embedded LWE secret. Extraction at the
configured slot gap yields `n=1305`; the final `RoundqQAlter` step
produces canonical mask/body words at `2^25` under that same LWE key.
Bind source slot, scale, modulus, convention (`b-<a,s>`), parameter
digest and key epoch. Do not feed this as a grid-aligned LWE or
rescale it straight to 4096. In `binfhe-base-scheme.cpp::EvalFloor`,
add `beta=128` and **reduce** each word modulo 4096 (`SetModulus`);
the first PBS uses that grid view but must return LWE at **`2^25`**
for subtraction. Its LUT is initialized with
`floor(Q/fmod) * f(b-j, ctMod, fmod)` at stride `4096/ctMod`.
Pinned CGGI applies `-a_i * (4096/ctMod)` for the positive-secret
indicator and the opposite monomial for the negative one. This
pinned LUT convention differs from the generated encrypted-LUT
fixture's initial body/shift convention; use explicit impulse and
wrap tests.

The return from **each** PBS is coefficient extraction of the ring
mask's transpose and the body's constant, then pinned binary64
`Q → qKS`, authenticated packed radix-32 switching back to the
**same** 1305-coordinate key, and pinned `qKS → fmod`. The exact
integer rounding variant stays a separate oracle/contract. Two PBS
subtractions complete a floor; the outer binary64 switches visit
`2^25 → 2^21 → 2^17 → 2^13 → 2^9`. Last PBS uses stride 8
and returns at 4096 with phases near `-1024/+1024`. Only these
small-modulus outputs go to `EvalFHEWtoCKKS(p=4, pmin=-1, pmax=1)`.
That conversion uses a CKKS encryption of the *same* LWE secret to
evaluate `b-A*s`, followed by modular approximation and slot
packing; it never asks the key owner to open a selector.

Next smallest test: **one first-floor PBS splice**, before attempting
the second LUT, whole sign or CKKS return. Use generated canonical
1305-coordinate `2^25` ingress with CKKS-export layout and known
phase; include nonzero high bits, both indicator signs, and a
negacyclic wrap. Verify the 4096 projection (with `+128`) differs
from rounding, and compare the LUT, accumulator coefficients,
transpose extraction and exact packed-output words to independent
oracles at `fmod=2^25`. Use fixed public fixture rows and enough
active coordinates for the schoolbook oracle; exercise pinned
geometry/digit extents with a sparse fixture backing and explicitly
report which rows are synthetic or skipped. Return to the original
key/epoch and check subtraction at `2^25`. Reject wrong modulus,
wrong key/epoch and late selected-row corruption before publication.
This closes the untested modulus-changing PBS interface without
claiming real CKKS ingress, sampler/noise parity, or a full pass.
The next evidence after that splice needs an actual isolated CKKS
export under the same epoch; geometry alone cannot qualify its
conversion error or the reverse approximation.

[openfhe-profile]: ../../benchmarks/native/openfhe_rosetta/README.md
[native-cggi]: ../../benchmarks/native/rosetta_cggi_step/README.md
[rosetta-window]: rosetta-reciprocal-round-trip.md#3-representations-homcomp-and-floor-without-a-roundingclamp-shortcut

### Parameter and ownership audit before a key-generating slot

- **No smaller dimension at unchanged pinned parameters.** The
  large-precision CGGI constructor uses the 54-bit ternary RLWE branch
  at `logQ=25`: the nominal HEStd classical-128 table permits 27 bits
  at `N=1024` and 54 at `N=2048`. It fixes the LWE dimension at 1305.
  Its 27-bit `logQ=11` path and the separate low-precision `STD128`
  convenience profile change the gadget/modulus ladder or LWE
  dimension, `q`, `qKS`, sign margin and return basis. The `STD128`
  name alone does not make those compatible. CKKS at depth 20 has
  an estimated `log2(QP)` bound of `60+20*40+1+8*60=1341`, above
  the `N=32768` ternary bound of 881. Even before auxiliary P, the
  Q budget leaves only 20 bits at that dimension. HYBRID partition
  changes alone cannot reach 32768. A shorter chain or different
  precision would require re-deriving the level schedule, comparison
  margin and return error. Treat these as different parameter studies.
- **Keep generation order and ingest directly.** Pinned serial
  `KeySwitchGen` visits `i → digit → position`. With the same uniform
  mask draw, Gaussian error draw, source/target residues and modular
  dot product, replace each vector append with a packed-row sink at
  that point. The backing ordinal now matches that order, including
  the reduced top extent, so it needs neither a transpose buffer nor
  reorder reads during generation. This creates exactly one fixed-base
  table. Simply streaming a serialization of the stock `BTKeyGen`
  result retains the whole dense key and can add file cache at peak.
  The native receiver must not reconstruct `LWESwitchingKeyImpl`;
  the bootstrap's key-switch site needs the packed accessor instead.
  The 32-bit fast path cannot represent either `qKS=2^35` or the
  54-bit RGSW prime. Chunking a dense in-memory table without changing
  ownership only shifts construction scratch.
- **Load existing CKKS rotation keys on their actual use edges.**
  The 27-key blanket inventory costs 58 MiB/key. Static generation
  includes keys absent from the non-argmin evaluator path: the
  negative sparse rotations and conjugation. Conservatively quote
  22 reverse rotation keys (including fold keys) plus relinearization
  as a phase-static peak, saving four full keys (232 MiB) if every
  inactive key has retired. Forward uses baby rotations and the
  sparse step at `+4`; reverse uses baby rotations, the wide fold
  through 1024, then the radix-4 sparse fold. The radix-4 fold uses
  one key at a time with shared pre-decomposed digits, so a narrow
  per-call provider can stream identical key objects without changing
  operations or rounding. Preserve the extended-basis accumulation
  and once-per-fold-level mod-down. Replacing a rotation by repeated
  smaller rotations, changing radix, or regenerating keys changes
  the noise/compute contract. A native provider requires removing the
  stock process-global all-keys assumption; some paths take a key map
  by value, so deleting an entry does not guarantee the last owner
  retired. Verify actual use/last-reference edges before removing
  keys from generation. No RSS credit for allocator retention or
  additional rotation-key file cache without measurement.
- **Separate roles and key lifetimes without changing the graph.**
  Use one request/epoch at a time. Client owns all secret keys, generates
  public/evaluation material once, and transfers that material before
  evaluation. Evaluator uses only authenticated immutable owners.
  Build/publish one backing at a time; close writer and retire transfer
  scratch before opening the next. For a shared local backing transfer
  the pinned read descriptor and manifest, not a cloned file. Cross-host
  transfer has two file/cache owners and must be metered separately.
  Per request, phase order is forward conversion → CGGI → return
  conversion → CKKS reciprocal/terminal ciphertext. The forward key
  need not be resident during sign; likewise the CGGI key and
  monomial tables are not used by the return. Give residency credit
  only after proving the relevant context/map/shared owners retire
  and charging reload I/O for later requests. Keep the encrypted
  reverse conversion key under its existing client/evaluator trust
  assumptions; moving it to the decrypting client mid-evaluation
  would not be an equivalent ownership schedule.

Parameter-only execution measures context construction and can confirm
dimensions and modulus inventories. It cannot measure any of these
key-residency savings. Next useful key-generating measurement would
sample per-role peak and host cache at generation, publication,
forward, sign, reverse and terminal barriers; it requires a separate
handoff and a qualified allocation bound first.

## Minimum odd-prime graph interface

The [ROSETTA numeric graph](rosetta-reciprocal-round-trip.md#3-representations-homcomp-and-floor-without-a-roundingclamp-shortcut)
requires three distinct edges. Lower-residency CGGI rows do not fill them:

1. **`homcomp_nonnegative(LweQ0, ComparisonKeys) -> LweQ0`.** The centered
   input phase is `2^16 * (2*(X-K)+1) + 2*e_X` with
   `|e_X| <= 2^16/64`, no centered wrap. At `X=K-1` and `X=K` the
   noiseless phases are `-2^16` and `+2^16` respectively; even worst
   admitted input error leaves `31*2^16/32` margin. Output phase is
   `RNE(q0/4096) * [X>=K] + e_cmp` under the named index secret. All
   three outputs must add compatibly; charge correlated error by a
   sum bound unless stronger evidence supports another bound. Segment
   phase error including encoding is `<1/4` cell before quantization.
   The fixed CGGI selector offset is not a HomComp tie contract.
2. **`quantize_phase_rne(LweQ0, IndexCorrectionKeys) -> RotationIndex4096`.**
   For `phi = b - <a,s_L> mod q0`, the output represents exactly
   `RNE(4096*phi/q0) mod 4096` under the bound index key, with no
   intermediate decryption. The rotation interface must name the exact
   grid-phase invariant, not just metadata saying modulus 4096.
   Apply to both segment S and the interval input after extraction and
   key switch. The interval phase includes the `+1` half-step shift;
   `I=RNE((2*(X-K_s)-B_s+1)/(2*B_s))`. Require all upstream phase error
   `<1/(2*B_s)` cell, uniformly `<1/8192`, before correction. Odd `q0`
   excludes an exact half-cell tie in integer ciphertext phase; preserve
   RNE for the rational grid specification. Componentwise rounding can
   err by `(1+||s_L||_1)/2` cells and cannot implement this edge.
3. **`blind_rotate_encrypted(RlweQ0, RotationIndex4096, RotationKeys) ->
   RlweQ0`.** Bind ring `Z_q0[Y]/(Y^2048+1)`, ciphertext domain and
   format, accumulator and index key identities, gadget/modulus basis,
   rotation-grid size and sign. For aligned `(a,b)` use public
   `Y^-b` on **both** accumulator components, then encrypted conditional
   `Y^(a_i*s_i)` rotations, giving `Y^-J` with
   `J=b-<a,s_L> mod 4096`. The wrap at exponent 2048 negates
   coefficients. Preserve the original masked accumulator and rotated
   error polynomial; charge new external-product noise separately.
   Trace or extraction belongs to the caller: four interval rotations
   followed by traces, segment-index rotation followed by extraction,
   and gathered selection followed by trace. PLLM's torus CMUX is an
   aligned sign-convention oracle, not an odd-prime implementation.

The missing items are HomComp's source attachment and bounds, a
phase-faithful encrypted index correction method (not a low-bit key
switch), and odd-prime encrypted-accumulator external products with
reviewed noise and key ownership. Each edge must specify input/output
domains, error norm and tail, failure/work count, scratch and key owners.
The existing proposal budgets ≤256 vector-wide failure events per
round trip, each ≤2^-93; a per-coefficient estimate or an unaudited
independence assumption cannot discharge that budget.
