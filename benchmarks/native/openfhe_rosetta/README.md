# Experimental CKKS/CGGI selector probe

This leaf probes one local four-entry causal softmax row. It begins with
maximum-shifted weights encrypted by the test key owner. The evaluator
reduces the live ciphertext to a denominator, switches three threshold
differences (plus a padding lane) from CKKS to large-modulus LWE, runs CGGI
sign, and switches the resulting bipolar encodings back to CKKS as bits. It
uses those encrypted bits to assemble a continuous reciprocal seed, refines
in CKKS, and multiplies the original encrypted weights by the result.

This is a selector adaptation. It does not implement ROSETTA's
HomComp/phase-floor protocol, encrypted RGSW accumulator lookup, or native
affine-output conversion. OpenFHE's `EvalFunc` bootstraps a public LUT, which
does not fill that gap. This leaf does not replace the SEAL conversion
refusal or qualify a trained request.

The probe uses the pinned serial, static, 64-bit OpenFHE 1.6.1 profile. In
the native source, `EvalSchemeSwitchingKeyGen` generates CGGI evaluation
material internally; a second `BTKeyGen` call is unnecessary. The switch
uses HYBRID CKKS key switching at nominal classical 128-bit parameters and
STD128 BinFHE. The reverse switch homomorphically decrypts LWE using a CKKS
encryption of the LWE secret. The in-process test gate exercises only an
evaluator function without a secret-key argument; role isolation, key
serialization, joint-key assumptions, and circuit privacy remain
unqualified. One client opens five diagnostic ciphertexts after evaluation
returns. Those openings are unsuitable for live deployment.

The clear oracle in `pllm.runtime.rosetta_segmented_reciprocal` separates
the exact secant/Newton approximation budget (`1/24^4` absolute error)
from selector ambiguity. A wrong selector at a threshold contributes zero
to the seed because the two secants meet there. The adjacent-sign
ambiguity function takes a caller-supplied phase radius in denominator
units; it does not establish a phase radius or model PBS and CKKS errors.
The bounded differences fit inside the signed LWE message interval with
gain 32 and `p = 2^25 / (2 * 128)`. That check excludes nominal modular
wrap only.

## Admission blocker

The pinned single-process profile does not fit the trained 8 GiB RSS
envelope under the planning budget below. `--parameters-only` constructs
the CKKS and CGGI parameters and checks the allocation dimensions. It
does not call either setup/key-generation API or load any model. Use an
exclusive short native slot for the build and parameter check.

On macOS arm64 the serial Release probe built against the installed pin.
`/usr/bin/time -l ... --parameters-only` matched the dimensions below:
0.49 s elapsed, 137,625,600 bytes peak RSS, zero reported swaps. This
measures parameter construction only.

### Whole-process allocation quote

OpenFHE source pin: `b59e1f291965f14fbee5172cd83a20f5b856204f`,
`NATIVE_SIZE=64`, `WITH_OPENMP=OFF`, `WITH_TCM=OFF`,
`PARTIAL_SUM_RADIX=4`. One key epoch, one evaluator call at a time, both
logical roles in one process, no serialization, checkpoint or Python parent.
CKKS HYBRID uses two Q partitions with `Q=21`, `P=8` limbs and degree 65536.
A full limb is 0.5 MiB. BinFHE uses ternary STD128, `n=1305`, `N=2048`,
`q=4096`, `qKS=2^35`, `baseKS=32`, and a fixed gadget base of `2^18`.

| Allocation | Basis | MiB |
| --- | --- | ---: |
| CGGI LWE key switching | `2048 * 31 * 7 * 1306 * 8` bytes; all highest-digit rows reachable | 4428.16 |
| CGGI blind-rotation key | `2 * 1305` RGSW encryptions, four retained rows of two degree-2048 polynomials | 326.25 |
| CGGI monomials | `2 * 2048` ring polynomials | 64 |
| CKKS rotation, conjugation, relinearization keys | `27 * 2` HYBRID digits, each two 29-limb polynomials | 1566 |
| CKKS client and transient BinFHE secrets | one CKKS private and two public Q polynomials, plus LWE secrets | 32 |
| Both switch directions and intermediate context | reverse two Q polynomials, forward one-limb intermediate ciphertext and HYBRID key, rounded up | 32 |
| Forward transform plaintexts and matrices | four `2+8`-limb diagonals plus small complex matrices | 20.01 |
| NTT/FFT, HYBRID RNS tables, metadata and cache | 32 MiB for four 64-bit twiddle/precon vectors across 32 full-sized primes; remaining provision for FFT, RNS tables, allocator headers and nested key objects | 128 |
| Key construction and BinFHE serial scratch | moved key rows, one in-progress HYBRID key, small-ring copies and thread-local polynomials | 128 |
| CKKS evaluator and terminal scratch | provision for 64 two-poly QP equivalents (128 full QP polys), covering live inputs and output diagnostics, BSGS extended variants/hoists, Paterson–Stockmeyer powers, sequential recursion and temporary key-switch operations | 1856 |
| Runtime and allocator retention | provision beyond per-object metadata for process base and free but retained allocations | 192 |

Total: **8.57 GiB** provisioning estimate for the probe, **10.71 GiB** with
25% planning margin. Scratch and allocator rows are conservative provisions,
not measured RSS or an allocator-enforced hard bound. Rows sum all stages,
even where key generation and evaluation scratch cannot coexist. The 25
rotations are the deduplicated union of `1..4`, positive powers of two up to
16384, `{-1,-2,-4}`, and radix-4 fold steps `k * 4 * 4^j < 32768` for
`k=1,2,3`. Conjugation and the multiplication key add two. The forward
diagonal depth keeps two Q limbs. The reverse is a wide `4 x 2048` transform;
it retains complex diagonals, four extended baby terms and only transient
encoded plaintexts, not 2048 full-sized RNS plaintexts. Its p=4 degree-118
Chebyshev path keeps at most eight baby powers, four giant powers and a final
product before sequential series evaluation.

`EvalSchemeSwitchingKeyGen` calls `BTKeyGen` once. KSK construction moves
nested vectors and `RingGSWBTKey` copies share the same keys; the context
field, one-entry base map and `EvalSign`'s handle do not triple ownership.
The parameter wrapper copy in `EvalSign` shares the LWE/RGSW parameters.
The 32-bit representations cannot represent `qKS=2^35` or the 54-bit RGSW
prime. The three-base variant generates three independent KSKs: their word
payloads alone exceed 12.97 GiB. Incremental generation inside the existing
API avoids a second key-sized construction buffer, but a sign bootstrap's
KSK traverses every input coordinate on every invocation. Reducing resident
bytes would require a different storage/evaluation boundary (for example,
audited seed expansion for uniform masks or streamed immutable key rows).
No parameter reduction, generated-key reuse across different key owners,
or unreviewed estimate of new noise/security is assumed here.

A split-process design needs its own quote: a second simultaneous complete
public/evaluation backing would add **at least 6.17 GiB** of KSK/BRK/CKKS
evaluation-key payloads before duplicate tables, serialization, and
allocator effects. An ownership transfer would need bounded frame buffers,
explicit retirement of producer backings, and a fresh aggregate RSS audit
including the client, provider, checkpoint loader, and oracle. No such
transfer is implemented by this probe.

### Selector work and paper-faithful gap

Three public thresholds (`1.5`, `2`, `3`) select four continuous secants.
The fourth lane is padding with coefficient zero. Current code performs
four signs; a three-value reverse switch can omit the padding sign if the
unused lane is proven irrelevant. `EvalSign` at `2^25` shrinks by 16 per
floor (`2*beta/q`); four floors at two PBS each plus the final sign PBS
give **36 PBS** per row, or **27** without padding work. This does not
change keys or cryptographic parameters. The secants meet at ties, so an
ambiguous bit at a tie does not change the ideal reciprocal. The CKKS/LWE
conversion error and the actual ambiguity radius still need measurement.

In ideal integer phase arithmetic each floor maps `v` to
`q * floor((v + beta) / q)` before switching to the next modulus. Around
zero, the first floor distinguishes `v < -128` from `v >= -128`; later
floors keep these sides separate. The equivalent nominal comparison offset
at gain 32 is `128 / (2 * beta * 32) = 1/64` denominator units. The
negative phase returns a CKKS bit of one (the secant correction applies
below the public threshold). A near-threshold oracle must account for this
nominal offset separately from measured CKKS→LWE, PBS and LWE→CKKS error.

The lowest reusable encrypted-accumulator interface is a blind rotation of
an existing two-component RLWE ciphertext under the accumulator key,
with a rotation-grid LWE under an independently identified index key.
Pinned CGGI's internal `RingGSWAccumulatorCGGI::EvalAcc` rotates both
encrypted components using the LWE mask; a wrapper must first rotate both
by the body, then check the aligned modulus, ring, domain, key identity
and sign convention. Public `EvalFunc` instead creates its own accumulator
with zero mask and a public test polynomial. PLLM's existing
`torus_cmux::blind_rotate_aligned_into` provides the aligned torus oracle;
the source-faithful path still needs an odd-prime/RNS backend with its own
material and noise contract.

An encrypted-accumulator wrapper alone cannot fix the phase boundary.
ROSETTA's HomComp must preserve the exact tie margin and emit a rotation
cell for the segment selector, and the encrypted floor needs
`RNE(4096 * phase/q0)` on the *whole* LWE phase. Rounding masks and body
separately can miss the intended cell by hundreds of cells. OpenFHE's
`EvalSign`/`EvalFloor` implement a different power-of-two modulus ladder;
they do not supply the odd-prime HomComp/phase-faithful index conversion
from the [ROSETTA specification](../../../docs/plans/rosetta-reciprocal-round-trip.md).

After admission, validate synthetic endpoint/interior and near-threshold
cases first. Compare the terminal denominator with an independent sum,
returned selector slots with the expected bits outside the phase margin,
the seed and refined reciprocal with an exact clear circuit, and normalized
weights with the direct clear softmax. Report each error separately with
remaining RNS towers, scale, conversion timings, and resource readings.
Only then bind the primitive to checkpoint-backed encrypted attention;
the current client inputs are weights, not trained tokens or encrypted
scores, and the probe has no KV state or token feedback.
