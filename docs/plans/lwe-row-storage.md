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
lazy-key hook: serial `KeySwitch` must consume `RowSource`, `RingGSWBTKey`
must own a read-only backing handle rather than widening/materializing
it, and `BTKeyGen` must build directly into the selected representation.
The same accessor works with dense rows for parity. These are integration
requirements, not modifications to the pinned source or its public API.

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

**Choose seeded masks** for lowest host residency, conditional on
cryptographic review. Start with one independently random 256-bit public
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
