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
unqualified. `--synthetic-debug-opens` opens the denominator, selectors,
seed, reciprocal and normalized output after evaluation returns.
`--synthetic-terminal-only` retains no diagnostic ciphertexts and opens
only the normalized output. Both modes use synthetic weights and hold
the two logical roles in one process. Both generate keys and require
separate admission. No argument selects a key-generating mode by default.

The clear oracle in `pllm.runtime.rosetta_segmented_reciprocal` separates
the exact secant/Newton approximation budget (`1/24^4` absolute error)
from selector ambiguity. A wrong selector at a threshold contributes zero
to the seed because the two secants meet there. The adjacent-sign
ambiguity function takes a caller-supplied phase radius in denominator
units; it does not establish a phase radius or model PBS and CKKS errors.
The bounded differences fit inside the signed LWE message interval with
gain 32 and `p = 2^25 / (2 * 128)`. That check excludes nominal modular
wrap only.

## Generated split-role forward export

The standalone client runs `EvalCKKStoFHEWSetup` and
`EvalCKKStoFHEWKeyGen` with the same four-slot CKKS profile, STD128
fixed GINX parameters, and a 27-bit intermediate modulus. It serializes
the public forward context, BinFHE parameters, automorphism keys, and
encrypted generated weights. It drops CKKS setup objects and static
key maps before a fresh evaluator starts. The LWE secret stays in the
client process for a single terminal phase check.

The evaluator reconstructs the forward precompute at exactly `1/4096`,
computes the encrypted denominator and threshold differences, and
exports one explicitly selected sample before `EvalSign`. The private
pipe transports 1,305 ordered canonical little-endian Q25 mask words
and one body word (10,448 bytes) under a versioned descriptor bound to
the slot, ephemeral epoch, client-assigned LWE key ID, and SHA-256 of
the serialized source. This is a trusted local launcher and private
temporary directory; the descriptor check does not authenticate an
untrusted remote evaluator or archive. No secret key is serialized.

After an authorized native build, set `BIN` to `pllm_openfhe_rosetta` and run:

```sh
.venv/bin/python -m benchmarks.research.rosetta_forward_export --native "$BIN" --slot 1
.venv/bin/python -m benchmarks.research.rosetta_forward_export --native "$BIN" --slot 2
(
for fault in slot epoch key; do
  .venv/bin/python -m benchmarks.research.rosetta_forward_export \
    --native "$BIN" --slot 1 --fault "$fault" \
    > "target/rosetta-forward-$fault.stdout" 2> "target/rosetta-forward-$fault.stderr"
  test "$?" -eq 1 && test ! -s "target/rosetta-forward-$fault.stdout" &&
    grep -F "verified forward $fault refusal: exit 1, no terminal output" \
      "target/rosetta-forward-$fault.stderr" || exit 1
done
)
```

The positive arms cover opposite centered phases. The independent
rational oracle predicts Q25 phases `6144`, `2048`, `-6144`, and
`18432` before reduction modulo `2^25`. The fixture acceptance
limit is 256 Q25 units; it is not a first-floor
margin bound. Each fault changes one descriptor field on an otherwise
valid export and requires rejection before terminal decryption.

Provisionally allow 180 s per cold role pair, 3 GiB sampled aggregate
RSS and a 1 GiB serialized forward bundle. Run arms sequentially and
measure build charges separately. The automorphism payload estimate is
232 MiB (rotations 1, 2, 4 and conjugation); key setup temporarily adds
an estimated 58 MiB for multiplication. This experiment stops
at the Q25 boundary; it creates no blind-rotation or packed-switch
backing and does not qualify first-floor composition.

### Public encoder certificate control (no-key packet)

`pllm_openfhe_encoder` observes the actual installed OpenFHE `MakeCKKSPackedPlaintext`
artifacts for the four generated scores and level-3 slot-zero mask. It exercises
the installed scalar add/multiply and both FLEXIBLEAUTO input alignments using
public zero/unit ring elements in metadata carriers; it creates no keys or
encrypted inputs. It reads coefficient-form words in every live tower and
checks every omitted coefficient is zero. Alignment words are taken before
the common rescale. The packet emits only these public artifacts and metadata.

`benchmarks.research.rosetta_public_encoder` regenerates ordered Q/P moduli
and the minimum primitive roots from the pinned administrative rules, verifies
the four real and degree-2 scales, and inverts the four logical embeddings
using directed rational nested radicals. It compares every retained CRT word
to the independently determined lift, including a degree-2 lift above 64 bits
and three scalar controls below, on, and above a half-cell. A packed reference
interval that does not determine a unique lift refuses. A backend word that
differs from that lift also refuses; this packet does not assume a libm error
bound. The verifier publishes upward-rounded per-item coefficient bounds only
after all checks pass, screening each against `1e-10`. Alignment bounds include
the effective gain under the exact scale metadata, before the rescale itself.

Source reconstruction uses the newly selected Q tower to compute the running
scale **before** choosing the next tower. The first three drops are
`1099512938497`, `1099510054913`, `1099516870657`; the level-3 degree-2 scale is
`0x1.000060002b400p+80`. This corrects the earlier audit's stale recurrence
for prime selection. The packet certifies only these generated public
artifacts with the stated context and trusted harness.

Future packet: use a clean checkout, the ordinary pinned OpenFHE 1.6.1
static/serial arm64 install (`OPENFHE_DIR`) and pinned `CMAKE`. Build only the
no-key executable, run it once, then verify its transcript and mutate one item
per fault arm. A discrepancy stops the packet; preserve the predeclared lift
and metadata. Use disposable output.

```sh
python3 -B -m benchmarks.research.rosetta_public_encoder --self-check || exit 1
WORK=$(mktemp -d "$PWD/target/rosetta-public-encoder.XXXXXXXX") || exit 1
"$CMAKE" -S benchmarks/native/openfhe_rosetta -B "$WORK/build" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=arm64 \
  -DCMAKE_OSX_SYSROOT="$(xcrun --show-sdk-path)" -DOpenFHE_DIR="$OPENFHE_DIR" || exit 1
"$CMAKE" --build "$WORK/build" --target pllm_openfhe_encoder --parallel 1 || exit 1
"$WORK/build/pllm_openfhe_encoder" > "$WORK/artifacts" || exit 1
python3 -B -m benchmarks.research.rosetta_public_encoder < "$WORK/artifacts" || exit 1
for arm in layout scale basis packed-word carry alignment half; do
  python3 -B -m benchmarks.research.rosetta_public_encoder --fault "$arm" \
    < "$WORK/artifacts" > "$WORK/$arm.stdout" 2> "$WORK/$arm.stderr"
  status=$?
  test "$status" -eq 1 && test ! -s "$WORK/$arm.stdout" &&
    grep -q '^public encoder certificate refused: artifact mismatch' "$WORK/$arm.stderr" || exit 1
done
```

Use unchanged 180 s / 3 GiB group RSS limits and normal pressure, headroom,
disk, zero swap growth, and pinned-input checks; record the build and probe
time, sampled group RSS excluding cache, transcript bytes and teardown.
The modeled transcript is under 16 KiB. A full Q polynomial holds 10.5 MiB
of raw words, excluding context tables, transforms, and copies.

#### Native evidence: `0e19513f`

One clean detached arm64 packet, CMake 3.31.10, pinned static/serial OpenFHE:
configure 0.207 s; serial Release build 1.602 s; installed-library probe
0.667 s, 13,325 B stdout; positive verifier 0.226 s, 468 B stdout. All 11
artifact bounds passed the `1e-10` screen. Upward-rounded bounds in units of
`1e-18`: scores `341061`, mask `443446`, `c3/c2/c1/c0`
`101845/431654/3259/795865`, both alignments `3`, half-cell controls
`227374/454747/227374`. The ordered Q/P basis and scale checks passed,
including the corrected third drop and level-3 degree-2 scale above.

All seven transcript mutations (layout, scale, basis, packed word, carry,
alignment, half-cell) exited 1 with the expected artifact mismatch and empty
stdout; each took 0.208–0.226 s. Sampled process-group RSS peaks, excluding
host page cache, were 347,914,240 B for the build, 103,088,128 B for the probe,
and 23,461,888 B across the verifier arms. Lowest sampled free+inactive
headroom was 11,337,449,472 B, free disk 35,608,735,744 B; pressure stayed
normal and Swapouts stayed at 92,303,281 pages. All 355 installed-file hashes
matched with `shasum -a 256 -c` before and after. Detached checkout, build and
transcript were removed. The earlier manifest-parser refusal never reached
checkout or configure.

#### Corrected conditional denominator recurrence

Use coefficient sup-error and directed ideal coefficient norms from
`coefficient_intervals` on the four exact Horner lane values at each step.
For a product of ideal operands `a,b`, propagate
`||a||₁ e_b + ||b||₁ e_a + 65536 e_a e_b`. Charge each scalar add by its
verified artifact radius. For gain `g` use `|g|e + |g−1| ||a||∞`: apply both
verified input alignments before their common drops, use
`S_i² / B_i` for multiply metadata, and `B_i / (q_drop S_(i+1))` for
rescale metadata (`B_i = binary64(S_i²)`). Rotation permutations preserve
the sup-error; the two rotate/add steps propagate `4e + 2r₁ + r₂`.
Then charge the third drop and the verified mask product. Exact four-slot
projection uses eight stride-8192 words and costs at most `8e`. The ideal
coefficients plus these radii stay below 4 and scales below `2^81`; all
active Q products exceed `2^100`, satisfying centered phase no-wrap.

| Terms included | Upper bound, denominator units | Q25 codes at 8,192/unit |
| --- | ---: | ---: |
| Verified public artifacts and scale gains only | `7.339e-11` | `6.013e-7` |
| Also charge centered two-component rescale, `(65536+1)/(2 S_next)` per drop on each operand | `4.684e-6` | `0.03837` |
| Also charge encryption and HYBRID premises below | `0.000372325` | `3.051` |

The full subtotal assumes the dense ternary and supported-noise encryption
charge `39(2·65536+1)/S₀`, centered componentwise drop rounding, and a
per-HYBRID-switch radius below `4.4e-19` for sampled evaluation-key error
and approximate modulus-down. These charges were not tested by the no-key
packet; no independence credit is used. The conditional subtotal exceeds
the `2^-13` observed-error target and excludes private decoder effects.
At threshold 2, exact Q12 numerator `11705` gives phase `7026`; public `+14`
preserves the original floor and moves residue `2930` to `2944`. Q12 is
already included against this rounded oracle. The 190-code ingress allowance
would leave over 186.949 codes for export and any remaining ingress terms;
no export bound is established.

### Explicit four-slot StC artifacts (source-only no-key packet)

`pllm_openfhe_explicit_stc` makes four period-eight complex diagonals using
the cyclic `column=(row+shift)%8` contract, repeated to 32,768 public encoder
slots. `MakeAuxPlaintext` encodes at level 19, degree one on the first two Q
towers and all eight ordered P towers. The gain is binary64 `(M/S20)/4096`.
The probe inspects coefficient-domain copies of the actual read-only objects
and passes those same objects to `EvalMultExt` without re-encoding. This is an
explicit transform; it does not read or validate stock `m_U0Pre`.

Two public level-19 carriers start at `S19`: `(11705/4096, 0, 0, 0)` and
the coefficient impulse `-2^37 X^4096`. Both have zero `c1`. The probe calls
public `MakeCKKSPackedPlaintext`, `KeySwitchExt`, polynomial
`AutomorphismTransform` (indices `5,25,125,625`), `EvalMultExt`,
`EvalAddExtInPlace`, `KeySwitchDown`, and `ModReduceInternalInPlace`.
The `+4` fold cancels odd 4,096-grid indices, leaving the 8,192 grid.
The verifier pins metadata and exact words at down (two Q towers, level 19,
degree two) and after the centered final drop (bottom M, level 20, degree one),
including zero `c1` at both boundaries. The public automorphisms model the
permutations only; they do not execute keyed rotations or the keyed Horner
helper. With zero P limbs after extension, this `KeySwitchDown` does not
measure keyed HYBRID phase error. The carriers start after alignment; the
producer, scalar alignment, threshold and `+14` adjustment are outside this
packet.

The independent Python verifier derives the ordered prime/root basis from the
public profile, reconstructs retained words by exact CRT, checks every
off-grid residue is zero, and bounds the four-diagonal normalized total
`l1 <= 1e-8` using directed inverse-root intervals. It separately computes
signed negacyclic automorphisms, products, fold, division by P and centered
last-limb rounding. Refusal arms change layout, whole-diagonal order,
modulus/root order, scale by one ULP, an early or late on-grid word, or an
off-grid word. A transcript is public diagnostic data; only the verifier
publishes a pass, after all checks. Synthetic parity and mutations are
lightweight checks; they do not establish installed artifact parity.

Future packet, after native authorization: use a clean checkout, the pinned
arm64 static serial OpenFHE 1.6.1 install and pinned `CMAKE`, and the same
355-input `shasum -a 256 -c` check from the manifest root before and after.
Build once and probe once. Stop on any unexpected mismatch; keep predeclared
expectations fixed. Use disposable outputs; retire them after recording
build, probe and verifier times, transcript bytes, sampled process-group RSS
(excluding page cache), and teardown. Preserve the 180 s / 3 GiB limits,
normal pressure, live headroom/disk checks and zero swap growth.

```sh
python3 -B -m benchmarks.research.rosetta_explicit_stc --self-check || exit 1
WORK=$(mktemp -d "$PWD/target/rosetta-explicit-stc.XXXXXXXX") || exit 1
"$CMAKE" -S benchmarks/native/openfhe_rosetta -B "$WORK/build" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=arm64 \
  -DCMAKE_OSX_SYSROOT="$(xcrun --show-sdk-path)" -DOpenFHE_DIR="$OPENFHE_DIR" || exit 1
"$CMAKE" --build "$WORK/build" --target pllm_openfhe_explicit_stc --parallel 1 || exit 1
"$WORK/build/pllm_openfhe_explicit_stc" > "$WORK/artifacts" || exit 1
test "$(wc -c < "$WORK/artifacts" | tr -d ' ')" = 29362029 || exit 1
python3 -B -m benchmarks.research.rosetta_explicit_stc < "$WORK/artifacts" || exit 1
for arm in layout diagonal-order order scale early late off-grid; do
  python3 -B -m benchmarks.research.rosetta_explicit_stc --fault "$arm" \
    < "$WORK/artifacts" > "$WORK/$arm.stdout" 2> "$WORK/$arm.stderr"
  status=$?
  test "$status" -eq 1 && test ! -s "$WORK/$arm.stdout" &&
    grep -q '^explicit StC verifier refused:' "$WORK/$arm.stderr" || exit 1
done
```

Estimated payload: 20 MiB of diagonal RNS words, 10 MiB per live extended
two-polynomial carrier, plus copies, retained lane buffers, the encoder/CRT
tables and arithmetic scratch. The 28.002 MiB frame holds 3,670,016 residues;
a full pass scans 3,669,120 off-grid words and checks 896 retained residues.
Budget frame buffering and copies in both processes and a full frame read
for every fault arm; these are arithmetic/storage counts, not timing or
RSS results. At the predeclared defect limit the existing conditional ledger
charges `<0.00049153` Q25 codes, leaving its previously quoted `>41.1938` and
`>74.2105` for settings 34 and 35. No headroom credit for synthetic parity;
all profiles remain on HOLD pending error certification and joint-view
parameter review.

#### Native evidence: `04f5a39c`

One clean detached arm64 packet used CMake 3.31.10 and pinned OpenFHE 1.6.1
static/serial Release. The no-key probe emitted exactly 29,362,029 bytes.
All four installed `MakeAuxPlaintext` objects met the directed normalized
total `l1 <= 5.8164e-14` against the `1e-8` limit. Full-support, ordered
Q/P basis, level, degree and scale checks passed. Both public carriers
matched every down and bottom word, including zero `c1`.

| Phase | Wall (s) | Peak sampled process-group RSS (bytes) |
| --- | ---: | ---: |
| Python self-check | 0.308 | 118,210,560 |
| CMake configure | 0.209 | 49,479,680 |
| Serial Release build | 1.625 | 352,485,376 |
| No-key probe | 0.639 | 242,335,744 |
| Positive verifier | 0.239 | 53,116,928 |
| Layout | 0.182 | 82,690,048 |
| Diagonal order | 0.201 | 53,149,696 |
| QP order | 0.178 | 53,084,160 |
| One-ULP scale | 0.187 | 53,084,160 |
| Early word | 0.182 | 57,311,232 |
| Late word | 0.209 | 82,542,592 |
| Off-grid word | 0.187 | 53,100,544 |
| Last byte removed | 0.054 | 311,296 |
| One byte appended | 0.032 | 311,296 |

All nine verifier faults exited 1 with empty stdout. Layout, QP order and
scale failed metadata/basis; diagonal order and the two on-grid words
failed the defect bound; the off-grid word failed support; both length
arms failed size. The length arms used the actual probe frame with the last
byte removed or a single ASCII `0` appended, invoking the ordinary verifier
without `--fault`.

RSS sums sampled process-group members and excludes host page cache;
brief arms can end between samples. Pressure stayed normal, swapouts
remained 92,303,281, and sampled free-plus-inactive memory and disk never
fell below 11,452,448,768 and 35,479,871,488 bytes respectively. All 355
installed pins passed `shasum -a 256 -c` from the manifest root before and
after. No surviving arm descendants; detached checkout, disposable build
and transcripts removed. This qualifies the explicit public artifact and
public-carrier arithmetic only. It gives no keyed rotation or HYBRID phase
bound, stock-cache parity, export validation, or new headroom credit.
All profiles remain on HOLD.

### Generated split-owner conversion oracle (Python only)

Run `python3 -B -m benchmarks.research.rosetta_split_owner`. The fixture
starts at bottom `M=1152921504606584833`, lane zero, under the original
65,536-coordinate dense ternary key. It uses the `coefficient_extraction`
contract: `(b0, a0, -a[N-1], ..., -a[1])`, phase `b + a·s`, no division or
key change. Two owners hold additive dense-key shares modulo M and add
matching shares of `b` to their local dot products. Only the public test
oracle receives both phase shares. It tests canonical carry subtraction
and exact nearest Q25 phase rounding; odd M makes an exact half-tie
impossible. The full numerator fits in 86 bits and cannot in general be
evaluated as a ring-64 truncation.

The fixed rounded denominator `11705/4096` maps to code `23410` before
centering. The public `-16370` shift (threshold `-16384`, alignment `+14`)
gives `7040`, with residue `2944` and unchanged original floor. The oracle
forms a synthetic `(A,B)` under the 1,305-coordinate output key, with
`B = phase + alignment + e + A·s (mod 2^25)`. The mask, key and noise are
declared deterministic test inputs, never sampled. An independent signed
negacyclic convolution, rational rounding of centered phases on both sides
of boundaries, and direct synthetic output phase check verify the arithmetic.
The predeclared budget is rounded up: conditional bottom-M error `6.272`
plus exact rounding `0.5` leaves `183.228` for output encryption and any
other uncharged terms; total `190` passes, `191` refuses with conditional
first-PBS bound `833`. No keyed bottom-M certificate or output-noise
certificate follows from the oracle.

The transcript models a single issued immutable request/source/lane/context,
key-domain and modulus binding. Mismatch or fault burns the issued fixture;
success, failure and mismatch cannot be replayed against that issuance.
Successful public trace: binding, consumed, owners retired, Q25 handoff.
Refusal returns fixed status with no payload. No share values, partial
phase, key words or intermediate ciphertext appear in modeled role events.
Only the sealed Q25 output goes to the evaluator, after modeled retirement;
the Python oracle can inspect all **public synthetic** inputs and provides
neither secure erasure nor cross-process replay protection.

Future roles require authenticated, noncolluding share owners isolated from
the evaluator and the full-key terminal recipient. Individual owners may
see the bound public dense ciphertext and their own secret/phase shares;
they may not receive the other owner's shares or any unmasked or partial
phase besides their own local share. The terminal key holder must not get
the ingress handoff. Actual transcript privacy, authenticated source
commitment and one-use ledger, sampler custody, and retirement of bridge
shares/scratch before Q25 handoff remain runtime obligations. The evaluator
view still includes original dense-key CKKS/automorphism artifacts, the
Q25 ingress sample and existing two-epoch material.

`coefficient_torus_conversion` is limited to binary dimensions at most
2,048 and component rounding; it does not implement this phase map.
Existing LWE row-switch references consume test rows; none supplies this
bridge. Party-local PUMA/share conversions and shared MPC offer ownership,
burn and Boolean-conversion patterns. The missing primitive is a bound
odd-M secret-shared carry/reduction and exact phase map composed with
joint randomized Q25 LWE formation, revealing only the final ciphertext.
No runtime or trust/routing change. Both HYBRID profiles remain on HOLD.

### Generated authenticated split-owner ingress

Run `.venv/bin/python -B -m pytest -q tests/test_rosetta_split_owner_ingress.py`.
Each owner signs one blinded phase-share commitment with its own pinned
Ed25519 identity. These fixture signing identities have no connection to HE,
LWE, or HYBRID keys. The verifier reads two fixed 96-byte frames (commitment,
signature) and returns only the issuance digest and two commitments. Request,
exact carrier digest, plan, lane, both key-domain/epoch digests, moduli,
material ID and ordered signer keys are bound into the digest; the role
ordinal is bound into the commitment and signature. The honest owner accepts
only canonical `0 <= phase < M` and keeps its phase and independent fresh
32-byte blind local. Tests use deterministic public witnesses. SHA-256 with
these private blinds is a computational hiding commitment under the hash
assumption; signatures authenticate the commitment only. An authorized signer
can sign opaque bytes without demonstrating a valid share. A negative control
exercises exactly that limit.

The verifier consumes one **locally admitted** pair, using the shared
`PreprocessingBurnLedger` / `SQLitePreprocessingBurnLedger`. Burn precedes
frame inspection; neither frame can select a material ID. The burn key
excludes the context, so re-signing the same material under a new epoch or
request cannot revive it. Wrong roles, malformed or tampered frames, replay
and ledger failure produce one refusal and no record. The tests check
simultaneous admission and database reopen after failure. Durability requires
a rollback-protected database; the fixture does not supply remote issuance,
transport, owner separation, secret erasure or a downstream consumption token.

**Reuse audit.** `shared_session.SharedPeerConnection` provides bounded
sequenced frames and bilateral commitment/nonces over an externally
authenticated transport; `replicated_peer` binds directed role epochs with
bounded queues and owned close, but its current protocol is replicated
decoder-specific. `shared_mpc.PartyRuntime` has party-local one-use ring-64
material and masked openings, not this modulus conversion.
`authenticated_mpc.AuthenticatedMPC` is an in-process two-share simulator;
`material_wire` checks corruption, not origin. PUMA's Boolean conversion
requires three replicated parties. `pllm_garble::shared_circuit` is the closest
two-party reference: fixed bounded Boolean wires, dealer-aided random OT,
one-use role state, and masked output shares. Its framing is not peer
authentication; it has no committed-private-input check, joint Q25 sampler
or ciphertext-only publication barrier. `coefficient_torus_conversion`
rounds components, not the secret phase.

**Committed-input preflight (generated, source model only).**
Run `.venv/bin/python -B -m benchmarks.research.rosetta_committed_input`
and the ingress tests above. The clear fixture checks both ordered commitment
openings against the admitted issuance without combining the phase shares.
Tests reject substituted phases, blinds, roles and key epochs, including a
valid signature over unrelated bytes. The literal SHA-256 lowering into
`BooleanCircuitBuilder` cannot fit `shared_circuit`'s 65,536-wire cap:
the 115-byte message has a 75-byte public prefix. Even folding the first
public block, two independent final blocks at 64 rounds each, pricing only
five 32-bit ripple adds per round at 161 wires each, need at least 103,040
wires. This floor excludes digest checks, phase arithmetic and output
masking. It does not rule out a different SHA lowering or a
reviewed committed-input mechanism. The shared circuit closure currently gets
ring sums rather than the raw role witness wires; sums cannot check these
ordered openings. Resolve both constraints before requesting a native slot.

**Protected conversion target.** Bind canonical phase inputs to both
attestations under the same issuance and take one Q25 blinding/body
contribution per owner (start with public fixture masks and noise). For canonical
shares `p0,p1`, `p0+p1 < 2M < 2^61`; subtract `M` conditionally on the
secret carry. For reduced `p`, compute
`floor((Q25*p + floor(M/2))/M) mod Q25` in secret (up to 86 numerator
bits). Odd `M` precludes ties; subtracting `M` from `p` for the centered
representative changes the unwrapped rounded result by exactly `Q25`.
Quantization remains at most 0.5 Q25 code; with the conditional 6.272-code
bottom-M bound, at most 183.228 codes remain for all other ingress terms.
This fixture measures no encrypted error.

For an actual output, generate a fresh jointly uniform public `A` under a
reviewed sampler/abort policy and let each owner contribute `A·s_i + e_i`
in Q25 using its target-key share and certified noise contribution. The
circuit adds both contributions and the public alignment to the rounded
wires, and masks the resulting **body**, not a separately reconstructible
phase. The evaluator can receive only `(A,B)` after authenticated completion
and retirement of both owners' one-use material. Exercise witness
substitution, wrong epochs, carry/wrap, rounding edges and injected
pre-publication failure before any sampler or trained checkpoint work.
No fresh LWE sample, sampler certificate or HYBRID evidence is produced by
the ingress test; both export profiles remain on HOLD.

### No-key intermediate switch provenance (source-only packet)

`pllm_openfhe_intermediate` uses the public `CCParams` block from
`SWITCHCKKSRNS::EvalCKKStoFHEWSetup`: depth zero, equal first/scaling modulus
settings, FIXEDMANUAL, REAL, inherited ring dimension, batch size and security
level, and the stock HYBRID defaults. It calls `GenCryptoContext` and reads
the installed parameter objects. It also uses the setup's public BinFHE
parameter constructor with STD128, GINX, no arbitrary functions or dynamic
mode, and output `logQ=25`. Neither constructor makes a key. Context generation
does use library-internal random witnesses for public prime/root construction;
this is distinct from sampling keys, ciphertexts, errors or a fresh-zero pad.
If those public witness draws are disallowed for a future run, the stock
constructor itself cannot be run under that restriction.

Direct observations in the planned transcript: exact ordered Q, auxiliary
and concatenated QP moduli and roots; configured profiles checked against
actual ring/order, batch, digit count and digit width; hexadecimal binary64
scale tables; BinFHE `n,N,q,Q,qKS`, base and digit count; public BSGS rotation
indices and transform-level setting. `SchSwchParams` is populated from the
outer context with the public setter; the switch setup is never called. The
independent Python verifier reconstructs the ordered bases, verifies
primality, congruence and primitive root order, and compares every row before
running the exact rational budget screen. Unknown or inconsistent artifacts
refuse; there is no pass mode based on newly observed expectations.

| Setting | Expected intermediate Q | Root (order 131072) | Actual bits | Conditional subtotal (Q25 codes) |
| ---: | ---: | ---: | ---: | ---: |
| 27 | 135135233 | 2413 | 28 | 8474.294007 |
| 33 | 8590983169 | 50741 | 34 | 211.603315 |
| 34 | 17180393473 | 102945 | 35 | 145.585192 |
| 35 | 34362359809 | 295322 | 36 | 112.568575 |

Pinned `SinglePrimeModuliGen` uses `NextPrime(FirstPrime(setting,131072),
131072)` here, not a prime search below `2^setting`. The historical
`132120577` is a valid NTT prime but fails the exact setting-27 provenance
check even with its own valid root. This resolves the source derivation;
installed parity remains pending. Each intermediate profile expects one Q
tower, one digit of width one, and one auxiliary tower `(1152921504606584833,
18043022392882)`, all at degree 65,536. This auxiliary modulus happens to
equal the outer bottom Q; the bases have different roles. Outer geometry
expects 21 Q towers, eight auxiliary towers, two digits of width 11, and
unchanged FLEXIBLEAUTO scales.

The planned no-key carrier observes `(level, degree, Q towers, scale)`
through the exact public alignment operations starting from the denominator
output metadata: `(3,2,18,0x1.000060002b4p+80)` → Compress
`(18,1,3,0x1.00009c004ed01p+40)` → scalar multiply and rescale
`(19,1,2,0x1.000064c36194ap+40)` before the explicit metadata reset to
`S19=0x1.0002998526e61p+40`. It uses one zero polynomial, no phase or noise
observation. The rest is **source reconstruction**, common to all settings:

- Sparse transform: four logical slots, test exponents `(1,5,9,13)` modulo
  16, `U1=i U0`, four diagonals, BSGS step four, rotations `1..4`
  (the sparse fold uses `+4`), and extraction stride 8192. The `LCF=1`
  plaintext schedule means two outer Q towers plus eight auxiliary towers,
  level 19, degree one and metadata scale `S19`. The existing `1/4096`
  transform input multiplier becomes `(1/4096) * (binary64(M)/S20)` before
  public diagonal encoding, with `M` the outer bottom modulus.
- The extended product is level 19, degree two with metadata scale
  `0x1.000533110ff13p+80`; sparse fold and `KeySwitchDown` leave two Q towers
  before the final rescale. That drops outer Q tower 1, giving level 20,
  degree one, one Q tower and scale `0x1.0002b70a50339p+40`. Only then does
  the first coefficientwise drop target intermediate Q.
- Actual transform plaintext words, live keyed transform/rescale metadata,
  approximate modulus-down and key-switch errors, coefficient drop/extract
  parity and actual export error are unavailable in this packet. The private
  transform plaintext precompute is behind the switch object's initialized
  state; the public rotation helper and carrier do not observe those words.

Budget screen charges the dense first drop under norm 65,536 (including
binary64), intermediate HYBRID under the stated noise/support assumptions,
conditional producer `3.051`, pad noise, and `76.5` for mask/body rounding.
That last charge assumes fresh same-key uniform masks under independent
ideal engine words conditional on prior history, and exact final rounding.
Stock export supplies neither this pad nor an exact-integer rounding
contract. Deterministic final rounding alone can cost `500.5`. The strict
LUT gate accepts `190` and refuses `191` (`191+833=1024`); the exact ledger
also checks remaining headroom equality and refuses a positive overrun.
Settings 34/35 leave approximately `44.415`/`77.431` codes only under
those premises, before still-missing threshold/scaling, sparse
slot-to-coefficient, outer HYBRID, and final rescale charges.

**Joint view for independent parameter review.** Inventory by owner,
modulus, key relation, and multiplicity across requests and epochs:

- Outer evaluator view: original dense-key CKKS public material actually
  provisioned, input/denominator and aligned ciphertexts, relin, rotation
  and conjugation keys, extended QP hoisted/rotated components and the
  bottom-M ciphertext. Distinguish keys generated by stock setup from keys
  retained or transported by the standalone roles.
- At intermediate Q: the dense-key ciphertext after the first drop; stock
  encrypted-zero template under its separate intermediate key; HYBRID
  A/B polynomials over intermediate Q×aux that switch the lifted original
  dense key to the zero-padded forward key, and the switched RLWE pair and
  extracted `(1305 masks, body)` per lane. Padding does not increase the
  number of independent forward secret coordinates. Record who sees each of
  these, even if transient; include correlations between lanes of one ring
  ciphertext and that the template exists separately from any proposed pad.
- Proposed same-forward-key pad and padded sum at intermediate Q, including
  separate visibility of pad, input and sum; rounded Q25 output; any Q25
  bootstrap material encrypting that forward key under per-epoch ring keys;
  selected ring-to-forward LWE KSK rows at `qKS=2^35`, base 32, seven digits,
  and both returned Q25 samples. Record key reuse, effective dimensions,
  sample counts, and allowed collusion across the complete view.

This inventory and public parameter checks confer no security finding or
authorization. All candidate export profiles remain on HOLD.

Future smallest packet: one pinned serial Release build and one no-key
probe invocation covering all four settings. Use the same clean checkout,
pinned install/manifest and resource preflight as the encoder packet. Verify
pins with ordinary `shasum -a 256 -c` before and after, from the manifest
root. Record configure/build/probe timings, transcript bytes, sampled group
RSS excluding cache, pressure, headroom, disk, swapouts and teardown. The
synthetic transcript is 3,522 B. Use
the existing 180 s / 3 GiB limits and disposable outputs. Stop on mismatch.

```sh
python3 -B -m benchmarks.research.rosetta_intermediate --self-check || exit 1
WORK=$(mktemp -d "$PWD/target/rosetta-intermediate.XXXXXXXX") || exit 1
"$CMAKE" -S benchmarks/native/openfhe_rosetta -B "$WORK/build" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=arm64 \
  -DCMAKE_OSX_SYSROOT="$(xcrun --show-sdk-path)" -DOpenFHE_DIR="$OPENFHE_DIR" || exit 1
"$CMAKE" --build "$WORK/build" --target pllm_openfhe_intermediate --parallel 1 || exit 1
"$WORK/build/pllm_openfhe_intermediate" > "$WORK/artifacts" || exit 1
python3 -B -m benchmarks.research.rosetta_intermediate < "$WORK/artifacts" || exit 1
for arm in historical-27 root aux digit scale level rotation order trailing; do
  python3 -B -m benchmarks.research.rosetta_intermediate --fault "$arm" \
    < "$WORK/artifacts" > "$WORK/$arm.stdout" 2> "$WORK/$arm.stderr"
  status=$?
  test "$status" -eq 1 && test ! -s "$WORK/$arm.stdout" &&
    grep -q '^intermediate profile check refused: artifact mismatch:' "$WORK/$arm.stderr" || exit 1
done
```

#### Native evidence: `34abee2a`

One clean detached arm64 packet using CMake 3.31.10 and pinned static/serial
OpenFHE 1.6.1 matched every predeclared artifact row. Installed setting 27
reported Q/root `(135135233, 2413)`. Settings 33/34/35 reported
`(8590983169, 50741)`, `(17180393473, 102945)`, and
`(34362359809, 295322)`. All four matched the shared auxiliary tower,
ordered Q/QP basis, one digit of width one, and both FIXEDMANUAL scales.
The outer ordered bases and FLEXIBLEAUTO scale tables, level-3 carrier,
level-18 compress, level-19 public rescale, rotation indices and BinFHE
parameters matched the table and schedule above. The keyed transform
schedule remains source reconstruction; the budget remains conditional.
All profiles stay on HOLD.

| Phase | Wall time (s) | Peak sampled group RSS (B) | Stdout (B) |
| --- | ---: | ---: | ---: |
| Python reference self-check | 0.650 | 23,527,424 | 79 |
| CMake configure | 0.225 | 42,516,480 | 520 |
| Serial Release build | 1.618 | 350,208,000 | 194 |
| Sole no-key probe | 0.669 | 158,285,824 | 3,522 |
| Positive verifier | 0.232 | 23,494,656 | 69 |

All nine verifier faults exited 1 with empty stdout and the fixed
`intermediate profile check refused: artifact mismatch:` prefix.

| Fault | Wall time (s) | Mismatch |
| --- | ---: | --- |
| historical-27 | 0.293 | row 18 (Q) |
| root | 0.283 | row 18 (Q) |
| aux | 0.286 | row 19 (aux) |
| digit | 0.278 | row 17 (geometry) |
| scale | 0.289 | row 21 (scale1) |
| level | 0.281 | row 12 (rescaled) |
| rotation | 0.292 | row 14 (public-rotation) |
| order | 0.290 | row 19 (aux) |
| trailing | 0.280 | row count |

Fault-arm peak sampled group RSS was 23,625,728 B. RSS is the sum over the
current phase's process group, excluding host page cache. Minimum sampled
free+inactive memory was 11,402,002,432 B and free disk 35,567,251,456 B.
Pressure stayed normal; Swapouts remained at 92,303,281 pages. All 355
install pins matched before and after via `shasum -a 256 -c` from the
manifest root. No descendants survived any phase. Detached source, build,
and transcripts were removed. No keys, ciphertexts, noise, or pad were
sampled; no keyed setup or export ran.

### Standalone generated CKKS denominator (source-only packet)

This opt-in control encrypts the fixed four scores `(0,-1/4,-1/2,-3/4)`.
The public fixture proves the maximum is zero. The independent alternating
Taylor 17/18 rational intervals isolate Q12 numerators `(4096,3190,2484,1935)`
in unique ties-even cells. The Horner cubic in the encrypted scores agrees
at these four nodes. Rotations `+1`, `+2` sum the width-four row; a plaintext
mask keeps logical slot zero. The target is `(11705/4096,0,0,0)`, with fixed
absolute tolerance `2^-13` on each logical lane. This is an observed-error
test, not a CKKS certificate or a continuous exponential/rounding circuit.

Pinned OpenFHE schedule (level, noise-scale degree): fresh plaintext and
ciphertext `(0,1)` at real-scale table entry 0; scalar multiply `(0,2)`;
two Horner ct products `(1,2)` and `(2,2)`. In
`ckksrns-leveledshe.cpp`, `AdjustLevelsAndDepthInPlace` aligns the fresh
multiplicand to the degree-2 operand; `AdjustLevelsAndDepthToOneInPlace`
drops one tower on both before each product. Scalar adds and rotations
preserve level and degree. Encode the mask at `(3,1)`; the
`c1lvl + compositeDegree == c2lvl` branch drops one tower from the sum,
then the plaintext multiply sets canonical `GetScalingFactorRealBig(3)`.
The result is `(3,2)`, 18 ordered Q towers, two polynomials, four logical
slots. The owner and evaluator verify scale exactly against that context
table; no successful sample is used to select metadata.

The trusted local launcher binds the fixed recipe, layout, request nonce,
key tag, and SHA-256 digests of the context, source, evaluation keys and
result. It reaps the keyless evaluator, rechecks the binding, and unlinks
the setup bundle before allowing a single private owner opening. The owner
checks result metadata before decrypting and all logical lanes afterward.
Only fixed status is emitted by the launcher after owner exit and directory
retirement. Faults require no opening and empty stdout. Expected refusal is
exit 1; unexpected failures, including premature native faults, exit 2.

Future packet: use a clean checkout of this source, the pinned OpenFHE
1.6.1 install (`OPENFHE_DIR`), and pinned CMake executable (`CMAKE`).
Use disposable outputs. No Rust build is needed. Run each arm once in a
fresh directory; stop on any unexpected status:

```sh
python3 -B -m benchmarks.research.rosetta_ckks_denominator || exit 1
WORK=$(mktemp -d "$PWD/target/rosetta-ckks-denominator.XXXXXXXX") || exit 1
"$CMAKE" -S benchmarks/native/openfhe_rosetta -B "$WORK/build" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=arm64 \
  -DCMAKE_OSX_SYSROOT="$(xcrun --show-sdk-path)" -DOpenFHE_DIR="$OPENFHE_DIR" || exit 1
"$CMAKE" --build "$WORK/build" --target pllm_openfhe_rosetta --parallel 1 || exit 1
BIN="$WORK/build/pllm_openfhe_rosetta"
for arm in none fixture recipe request layout context malformed level key scale slots result; do
  python3 -B -m benchmarks.research.rosetta_ckks_denominator \
    --probe "$BIN" --work-root "$WORK" --fault "$arm" \
    > "$WORK/$arm.stdout" 2> "$WORK/$arm.stderr"
  status=$?
  if [ "$arm" = none ]; then
    test "$status" -eq 0 &&
      test "$(cat "$WORK/$arm.stdout")" = "generated CKKS denominator diagnostic passed" || exit 1
  else
    test "$status" -eq 1 && test ! -s "$WORK/$arm.stdout" &&
      grep -Fx "generated CKKS denominator diagnostic refused" "$WORK/$arm.stderr" || exit 1
  fi
done
```

Use existing 180 s / 3 GiB sampled group RSS limits and normal pressure,
headroom/disk and zero-swap-growth checks. Record build and role times,
sampled group RSS (excluding page cache), peak logical and allocated
temporary bytes, pinned-input hash parity, and retirement. The launcher
enforces the shared role deadline; RSS and host checks belong to packet
supervision. Estimated raw payloads: three 58 MiB evaluation keys, 21 MiB
source and 18 MiB output, or 213 MiB if all overlap. Serialization overhead,
context, key setup and evaluation scratch are additional. The forward
packet below measured up to 619.17 MiB group RSS for different work; there
is no direct performance comparison. No reciprocal, forward export, PBS,
checkpoint or trained claim is part of the packet.

#### Native evidence: `d9266af5`

The exact detached arm64 checkout passed the reference (0.060 s), pinned
CMake 3.31.10 configuration (0.238 s), and serial Release build
(AppleClang 21.0.0, 11.796 s, 1,441,841,152 B sampled group RSS).
The positive arm passed the predeclared input and final metadata checks
and the private `2^-13` check on all four logical lanes against
`(11705/4096,0,0,0)`. No output metadata was chosen from the sample.

| Arm | Exit | Wall (s) | Peak sampled group RSS (B) |
| --- | ---: | ---: | ---: |
| Positive | 0 | 2.184 | 814,432,256 |
| Fixture | 1 | 0.860 | 402,063,360 |
| Recipe | 1 | 0.861 | 402,079,744 |
| Request | 1 | 0.822 | 402,063,360 |
| Layout | 1 | 0.838 | 402,538,496 |
| Context | 1 | 0.908 | 402,259,968 |
| Malformed source | 1 | 0.804 | 402,194,432 |
| Level | 1 | 1.527 | 814,284,800 |
| Key | 1 | 1.509 | 814,366,720 |
| Scale | 1 | 1.475 | 814,481,408 |
| Slots | 1 | 1.501 | 814,399,488 |
| Result | 1 | 1.686 | 819,773,440 |

The positive evaluator was visible at samples from 1.271 to 1.725 s
after launch; the owner was visible from 0.110 to 2.052 s. These are
sample spans at roughly 0.11 s cadence, not operation timers. Group RSS
sums launcher, owner and evaluator resident sizes on role arms and
excludes host page cache. Peak positive live storage was 223,374,849 B
logical / 223,383,552 B allocated. Logical file sizes were 1,675 B
context, 22,023,321 B source, 121,646,241 B rotation keys, 60,824,841 B
multiplication keys and 18,878,771 B result.

The positive status requires the owner to complete its single decryption
after evaluator reap and bundle unlink; the launcher emits status after
owner reap and directory removal. All eleven faults had empty stdout and
the exact fixed refusal on stderr. Six provenance faults refused before
evaluator launch, four metadata faults used the evaluator's specific
pre-serialization refusal, and the result fault refused at the digest
gate after evaluator retirement. Those exit paths precede the only
opening command; counts are established by the checked control paths,
without a separate decryption tracer. No values, keys or ciphertext
were published.

Pressure stayed normal; minimum sampled free plus inactive memory was
11,618,975,744 B and minimum free disk was 35,338,252,288 B.
Swapouts stayed at 92,303,281 pages. No role or bundle remained; the
detached checkout and disposable build were removed, and all 355
installed OpenFHE file hashes matched. This validates one generated
observed-error fixture only.

### Native evidence: `b62a826b`

Absolute cached CMake 3.31.10 and AppleClang 21 configured against
the pinned installed OpenFHE 1.6.1 package. The serial Release build
took 11.74 s and peaked at 1,312.19 MiB sampled process-group RSS.
All 361 source and installed input hashes matched before and after.

| Arm | Result | Wall time (s) | Sampled group RSS (MiB) |
| --- | --- | ---: | ---: |
| Slot 1 (positive phase) | −12 Q25 units | 1.93 | 409.25 |
| Slot 2 (negative phase) | −5 Q25 units | 1.57 | 618.25 |
| Wrong slot | Exit 1; empty stdout | 1.55 | 618.27 |
| Wrong epoch | Exit 1; empty stdout | 1.68 | 567.09 |
| Wrong key ID | Exit 1; empty stdout | 1.54 | 619.17 |

RSS was sampled about once per second. Darwin's separate command
maximum-RSS measurements were 590.73–591.30 MiB across role arms.
Each evaluator export carried 10,448 bytes of Q25 words plus a
174-byte descriptor. The launcher sent those fields plus a 65-byte
source commitment to the client (10,687 bytes before any refusal).
Per arm the measured bundle was 335,576,068 B logical and
335,585,280 B allocated. These are local file and pipe sizes.
All three faults failed at the descriptor check before decryption.
Both roles retired per arm, all five fixture directories and the
disposable CMake directory were removed, and host pressure stayed
normal with unchanged swapouts.

### Generated opaque single-branch ingress

`rosetta_opaque_branch` uses the real Q25 export at slot 1 and the
forward client's actual LWE key. The client samples a fresh degree-2048
ring key with `KeyGenN`, a noisy encryption of the initial LUT, and
four coefficient-domain rows with OpenFHE's pinned `RGSWEncrypt`.
The rows encrypt the positive indicator at public coordinate 0. The
launcher rejects a zero projected shift rather than counting it as
rotation coverage. It never selects a coordinate or retries based on
the secret. The negative indicator, remaining coordinates, packed
switch, and first-floor subtraction are outside this control.

The local launcher binds the fixed branch and geometry, entire Q25
export (including slot, epoch, key ID and source digest), shift,
encrypted accumulator, and ordered row bytes. It supplies the manifest
over the private evaluator pipe and the rows through a distinct
read-only backing. The ring key is fresh per frame; neither secret,
the indicator, the random draws, nor a phase is serialized to the
launcher or evaluator. This is a trusted local experiment.
The deterministic public sparse and dense fixtures remain arithmetic
controls; their rows aren't used with the actual key.

The independent schoolbook oracle checks all 4,096 output coefficients
and 2,049 extraction words before the client receives the extraction.
The client alone checks the centered terminal error against the ideal
conditional negacyclic rotation, including its wrap sign, with a
predeclared absolute bound of `2^37` ring-Q units. This fixture bound
covers initial noise, approximate decomposition and gadget noise; it
does not establish a distribution tail, a guarantee for 1,305
coordinates, or a security claim.

After a separate native START, set `CMAKE` to the approved absolute
CMake 3.31.10 executable and use fresh disposable build directories
under `target/`. From workspace root:

```sh
"$CMAKE" -S benchmarks/native/openfhe_rosetta -B "$DISPOSABLE_CMAKE_BUILD" \
  -DCMAKE_BUILD_TYPE=Release \
  -DOpenFHE_DIR="$PWD/target/openfhe-v1.6.1/install/lib/OpenFHE"
"$CMAKE" --build "$DISPOSABLE_CMAKE_BUILD" --target pllm_openfhe_rosetta --parallel 1
CARGO_TARGET_DIR="$DISPOSABLE_CARGO_TARGET" cargo +1.85.1 build \
  --manifest-path benchmarks/native/rosetta_cggi_step/Cargo.toml \
  --release --locked --offline -j1
```

Set `BIN` and `ROTATION` to the two built executables:

```sh
.venv/bin/python -m benchmarks.research.rosetta_opaque_branch \
  --native "$BIN" --rotation "$ROTATION"
.venv/bin/python -m benchmarks.research.rosetta_opaque_branch \
  --native "$BIN" --rotation "$ROTATION" --late-row \
  >target/rosetta-opaque-late.stdout 2>target/rosetta-opaque-late.stderr
test "$?" -eq 1 && test ! -s target/rosetta-opaque-late.stdout &&
  grep -F 'verified opaque late-row refusal: ordinal 3 after 3 verified reads; no terminal output' \
    target/rosetta-opaque-late.stderr
```

The positive arm reads four rows (131,072 B) and uses 14 NTTs
for the single product. The refusal arm reads the fourth row and
rejects it after authenticating the first three. Client material is
163,840 B including the accumulator, with 128 B of row tags from the
launcher; the terminal extraction pipe carries 16,392 B on success
and zero bytes on refusal. The client samples 10,240 uniform and
10,240 Gaussian ring coefficients across the accumulator and four
rows. Provisionally allow 180 s, 3 GiB sampled aggregate RSS, and up
to 1 GiB forward bundle plus the 128 KiB backing per arm; count both
builds separately. The prior forward-only arms peaked at 619.17 MiB
sampled RSS.

Native validation of `53e92117`: cached CMake 3.31.10 and the pinned
OpenFHE 1.6.1 install configured in 0.24 s / 27.52 MiB and built in
11.57 s / 1,338.28 MiB. The Rust 1.85.1 locked, offline serial release
build took 44.28 s / 852.91 MiB. RSS figures are sampled process-group
peaks on Darwin.

| Arm | Result | Wall (s) | Sampled group RSS (MiB) | Peak sampled fixture allocation (B) |
|---|---|---:|---:|---:|
| Positive | Exact 4,096 accumulator and 2,049 extraction words; private bound passed | 4.37 | 1,162.00 | 335,716,352 |
| Late row | Exit 1 at ordinal 3 after three authenticated reads; empty native and launcher stdout; no client opening | 1.60 | 1,160.89 | 335,585,280 |

Positive counted four positioned reads (131,072 B) and a
335,576,068 B logical forward bundle. Each arm received a
10,622 B Q25 export including its descriptor, and the
client sent 163,840 B of opaque material. Only positive sent the
16,392 B extraction back to the client. The late arm's backing could
retire between allocation samples, so its sampled peak is not an
allocation measurement for that backing. Both builds and both
fixture directories were removed; role processes retired, pinned
inputs were unchanged, and host swapouts stayed at 92,303,281.

### Generated compact selected-row sampler pilot

This separate opt-in mode keeps the validated Q25 export, fixed
coordinate 0 positive branch, and exact 4,096/2,049-word oracle.
Forward and rotation evaluators exit before row issuance. The original
client owns both secrets and accepts exactly one oracle-checked
extraction from the trusted local launcher followed by EOF. It
validates the entire frame before drawing any sample. Appending a
second request refuses before issuance; the client exits after the
first batch and has no retry path under that key pair.

The public selection rule takes the first 256 ascending canonical
full-table ordinals among the extraction's nonzero radix-32 digits,
after pinned binary64 Q-to-`2^35` conversion. Canonical order is
coordinate, digit, then position. The native half-cell witness
`9007199254964224` must convert to `17179869185`; exact half-up gives
`17179869184` and omits the unit digit. No witness alters the real
extraction. The `2^35`-to-Q25 conversion and return remain outside
this pilot.

The per-row sampler uses OpenFHE `SwitchModulus`, full-width uniform
masks and `GetDggKS().GenerateInteger`, with the original forward key
as target and the fresh branch ring key as source. This reproduces
the selected rows' sampling law; it does not reproduce a dense
table's draw sequence. The launcher checks native ordinal order against
its own derivation, compares packed bytes to an independent wide-integer
oracle, and seals a separate manifest bound to rotation and extraction.
The verifier re-derives the expected set before opening the read-only
backing, unlinks it, and checks each positioned read and canonical
padding. The late-row arm flips the last stored row after its tag is
computed. The pilot has no key-switch arithmetic, extraction opening,
noise report, or ciphertext return, even on success. Row selection is
visible in this generated local control.

After separate native START, use the two disposable builds above and
run each arm once from the workspace root:

```sh
(
.venv/bin/python -m benchmarks.research.rosetta_opaque_branch \
  --native "$BIN" --rotation "$ROTATION" --selected-pilot || exit 1
for fault in late set replay; do
  .venv/bin/python -m benchmarks.research.rosetta_opaque_branch \
    --native "$BIN" --rotation "$ROTATION" --selected-pilot --pilot-fault "$fault" \
    >"target/rosetta-selected-$fault.stdout" 2>"target/rosetta-selected-$fault.stderr"
  test "$?" -eq 1 && test ! -s "target/rosetta-selected-$fault.stdout" || exit 1
  case "$fault" in
    late) expected='digest mismatch after 255 authenticated reads; no ciphertext return' ;;
    set) expected='duplicate ordinal refusal before backing access' ;;
    replay) expected='duplicate extraction refusal; zero row bytes' ;;
  esac
  grep -F "$expected" "target/rosetta-selected-$fault.stderr" || exit 1
done
)
```

Per issuing arm: 334,080 uniform mask words and 256 Gaussian errors;
2,675,712 B on the row pipe including ordinals, 1,462,784 B of
contiguous backing with no holes, plus 9,216 B of ordinal/tag
payload. Sampling and staging stream one row at a time. Provisionally
retain 180 s, 3 GiB sampled aggregate RSS, and up to 1 GiB forward
bundle plus rotation and packed backings per arm. Measure sampler and
packing wall time, peak RSS, and actual allocation before pricing
the complete selected set. Stop at unexpected failures, including a
zero projected shift.

Native evidence for exact `9fa8df8f`: built from a clean detached
tree with CMake 3.31.10 Release (serial) and Rust 1.85.1 Release
(`--locked --offline -j1`). Configure took 0.24 s / 80.53 MiB, CMake
build 12.51 s / 1,361.11 MiB, and Cargo build 46.09 s / 867.05 MiB
(Darwin sampled process-group RSS).

| Arm | Wall time | Peak group RSS | Peak sampled fixture allocation |
| --- | ---: | ---: | ---: |
| Positive | 4.78 s | 1,165.12 MiB | 336,711,680 B |
| Late row | 4.21 s | 1,161.36 MiB | 336,834,560 B |
| Wrong selected set | 4.03 s | 1,162.28 MiB | 336,855,040 B |
| Replay | 3.79 s | 1,161.38 MiB | 335,716,352 B |

Positive matched all 256 selected ordinals and the independent
packing oracle; all 256 positioned reads authenticated. Late
rejected ordinal 8,192 after 255 authenticated reads. Set rejected
the duplicate ordinal before opening the backing. Replay rejected
duplicate extraction before issuing any row bytes. Each refusal
exited 1 with empty public stdout. No arm opened the extraction or
returned a ciphertext.

Positive forward bundle was 335,576,068 B logical. Each issuing arm
staged 2,675,712 B of row-pipe records into 1,462,784 B of logical
packed backing plus 9,216 B of ordinal/tag payload. Sampled packed
allocation peaks were 1,126,400 B (positive), 1,249,280 B (late),
and 1,269,760 B (set); these samples do not establish final allocated
size because the backing is short-lived. Each role retired, all
fixture and build directories and the isolated checkout were removed,
and 355 installed OpenFHE inputs stayed hash-identical. Host pressure
stayed normal and swapouts remained at 92,303,281. Logs:
`target/rosetta-selected-native.02o8z784/`.

### Generated full selected-row return for one branch

`--selected-return` extends only slot 1, coordinate 0, the positive
indicator branch. It derives the **complete** selected set from the
exact 2,049-word extraction. The client validates one issuance frame
before sampling, emits the sorted ordinals using the pilot sampler,
and then accepts either EOF (retire without opening) or one terminal
frame followed by EOF. Forward and rotation evaluators have already
retired. The compact backing has no full-layout holes; its manifest
binds the exact set to the export, rotation request, extraction and
return domain.

The consumer reads in **coordinate, low-to-high digit position** order,
which differs from staging order. It uses the existing packed switch
arithmetic. A streaming independent oracle derives ordinals by bit
slicing, sums columns from the raw opaque words, and rounds the
`2^35` result to Q25 with integer shift and wrap. Compare all 1,306
words before sending the sole terminal frame. The pinned binary64
Q-to-`2^35` witness remains active in the client: `9007199254964224`
maps to `17179869185`, vs `17179869184` for exact half-up. The
`2^35`-to-Q25 leg is exact in binary64; 511/512/513 round to
0/1/1, and the corresponding upper-edge residues wrap at
`2^35 - 512`.

Only the original client opens the Q25 terminal result under its
actual forward key. The declared gate is **absolute centered
residual ≤ 2,048 Q25 units** against the exact half-up Q25 image of
the partial-branch ideal. This is a generated trial acceptance
bound, covering the combined ring residual, both conversions, and
switch-row noise; no intermediate phase or component noise is
opened. No ciphertext is published. This test covers one partial
branch and its return; it does not perform the full first floor.

After a separate native START, use the same clean detached build and
disposable outputs as the pilot. Run each arm once under normal host
pressure and the resource monitor:

```sh
(
.venv/bin/python -m benchmarks.research.rosetta_opaque_branch \
  --native "$BIN" --rotation "$ROTATION" --selected-return || exit 1
for fault in late set replay; do
  .venv/bin/python -m benchmarks.research.rosetta_opaque_branch \
    --native "$BIN" --rotation "$ROTATION" --selected-return --return-fault "$fault" \
    >"target/rosetta-return-$fault.stdout" 2>"target/rosetta-return-$fault.stderr"
  test "$?" -eq 1 && test ! -s "target/rosetta-return-$fault.stdout" || exit 1
  case "$fault" in
    late) expected='authenticated reads; no terminal output' ;;
    set) expected='duplicate ordinal refusal before backing access; no terminal output' ;;
    replay) expected='replay refusal; zero row bytes' ;;
  esac
  grep -F "$expected" "target/rosetta-return-$fault.stderr" || exit 1
done
)
```

Late corruption targets the last **consumed** ordinal and requires
exactly `selected_count - 1` authenticated reads. Set corruption
must refuse before opening the backing. Both close the original
client's pipe without sending a terminal frame. Replay sends two
issuance requests in the initial frame and must refuse before drawing
or emitting rows. Stop on any unexpected fault, without retry.

Per issuing arm, maximum 14,336 rows: 18,708,480 uniform mask
words and 14,336 Gaussian errors; 149,839,872 B of raw row-pipe
records plus 7 B issuance acknowledgement; 81,915,904 B packed
backing and 516,096 B of logical ordinal/tag metadata. Additional
traffic: 16,392 B extraction plus 2 framing bytes, and 10,448 B of
terminal words plus opcode (positive only). Generation and packing
retain one row at a time; native ordinal descriptors use at most
224 KiB, and the Python owners retain ordinal/tag objects and fixed
word accumulators rather than all row contents. Allow 80 MiB extra
fixture scratch beyond the forward bundle and rotation backing.
Trial limits: 180 s and 3 GiB sampled aggregate RSS per arm; these
are admission limits, not full-return measurements. Pilot measured
4.78 s and 1,165.12 MiB (positive); don't extrapolate its whole-arm
time by row count because forward key generation dominates setup.
The dense generated Python mock completed 13,874 rows in 18.84 s
(145,011,048 B raw records, 79,276,036 B logical packed, 499,464 B
ordinal/tag metadata), including staging, both exact word paths and
mock terminal framing. A smaller mock refused the final consumed row
after 335 authenticated reads and passed both early refusal arms.
These mock timings exclude native sampling, forward export and rotation.

Native evidence for exact `5233b299`: configured in 0.26 s / 28.84
MiB, built serial CMake 3.31.10 Release in 11.77 s / 1,362.22 MiB,
and built Rust 1.85.1 Release (`--locked --offline -j1`) in 45.35 s /
883.22 MiB. RSS is Darwin sampled process-group RSS.

| Arm | Wall time | Peak group RSS | Issued rows | Raw records | Logical packed | Ordinal/tag payload |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Positive | 24.72 s | 1,164.38 MiB | 13,859 | 144,854,268 B | 79,190,326 B | 498,924 B |
| Late row | 24.67 s | 1,171.17 MiB | 13,858 | 144,843,816 B | 79,184,612 B | 498,888 B |
| Wrong selected set | 18.95 s | 1,165.14 MiB | 13,902 | 145,303,704 B | 79,436,028 B | 500,472 B |
| Replay | 4.10 s | 1,161.66 MiB | 0 | 0 B | 0 B | 0 B |

The positive arm matched the complete selected set and all 1,306
Q25 words before the single client opening passed the private
±2,048-unit gate. The late arm rejected ordinal 444,289 after
13,857 authenticated reads. The malformed set was refused before
backing access; replay was refused before any row issuance. Each
refusal exited 1 with empty public stdout and no terminal frame or
opening.

The sampled backing-growth spans were 14.69 s, 15.15 s and 15.07 s
for positive, late and set. These cover overlapping sampling and
packing; sampler-only time was not instrumented. Peak sampled
packed allocation was 84,762,624 B, 84,893,696 B and 83,943,424 B
respectively, distinct from logical packed size. Peak sampled total
fixture allocation was 420,478,976 B (late); replay staged no packed
backing. All roles retired and the fixtures, disposable builds and
detached checkout were removed. All 355 OpenFHE install hashes
matched. Pressure stayed normal and swapouts remained at
92,303,281. Logs: `target/rosetta-return-native.gz6lulcl/`.

### Generated two-sign return, slot 1 / coordinate 0

Add `--two-sign` to `--selected-return` to sample both `[s0 = +1]`
and `[s0 = -1]` once under the original forward and ring keys. The
client sends four positive rows followed by four negative rows under
a distinct transcript domain. It neither reveals the indicator nor
chooses keys to force a sign. The evaluator consumes all eight rows
using the **same pre-update digits** for both external products,
applying `X^-a0 - 1` and `X^+a0 - 1` respectively. Python schoolbook
checks every accumulator coefficient and extraction word before the
existing complete selected return. Its independent oracle compares
all 1,306 Q25 words before the client alone opens the terminal under
the unchanged ±2,048 Q25 bound, now against the private signed ideal.

Public noiseless controls exercise positive, negative, zero, and
artificial simultaneous indicators across negacyclic wrap. The last
case distinguishes shared digits from re-decomposing after the first
branch; it is not a possible ternary-key indicator pair. The positive
control also checks the existing one-sign reference result:

```sh
.venv/bin/python -m benchmarks.research.rosetta_opaque_branch --public-signed-effects
```

The Python controls passed in 10.90 s at 29.30 MiB maximum RSS.
Mocked BRK and KSK refusal checks withheld the terminal frame; the
KSK mock targeted the last consumed row, which was not the largest
ordinal, and rejected after 328 authenticated reads.

After a separate native START, use the same pinned clean detached
builds and provisional per-arm limits as the one-sign return (180 s,
3 GiB sampled group RSS, 1 GiB forward bundle plus bounded backings).
Run each arm once and stop at unexpected failures, including a zero
projected shift. Supply `--rotation` to the public controls to check
the standalone Rust path, then run the three actual-key arms:

```sh
(
.venv/bin/python -m benchmarks.research.rosetta_opaque_branch \
  --public-signed-effects --rotation "$ROTATION" || exit 1
.venv/bin/python -m benchmarks.research.rosetta_opaque_branch \
  --native "$BIN" --rotation "$ROTATION" --selected-return --two-sign || exit 1
for fault in brk late; do
  .venv/bin/python -m benchmarks.research.rosetta_opaque_branch \
    --native "$BIN" --rotation "$ROTATION" --selected-return --two-sign --return-fault "$fault" \
    >"target/rosetta-two-sign-$fault.stdout" 2>"target/rosetta-two-sign-$fault.stderr"
  test "$?" -eq 1 && test ! -s "target/rosetta-two-sign-$fault.stdout" || exit 1
  case "$fault" in
    brk) expected='ordinal 7 after 7 verified reads; no terminal output' ;;
    late) expected='authenticated reads; no terminal output' ;;
  esac
  grep -F "$expected" "target/rosetta-two-sign-$fault.stderr" || exit 1
done
)
```

BRK fault corrupts row 7, withholding the rotation transcript and
any row issuance. KSK fault targets the last consumed ordinal and
requires precisely `selected_count - 1` authenticated reads, with no
terminal frame. The original client retires on EOF in both faults;
the forward and rotation evaluators have already exited. Existing
malformed-set and replay faults remain available with `--two-sign`.

Per actual-key arm: 262,144 B of BRK rows plus a 32,768 B encrypted
accumulator; 18,432 uniform and 18,432 Gaussian ring coefficients.
Selected KSK budget is unchanged. Relative to the measured one-sign
arm, add 131,072 B BRK scratch and one schoolbook external product.
This is a budget comparison, not a measured two-sign native run.
A sampled real-key arm executes both branches but may exercise only
one nonzero indicator or neither. This gate does not cover more than
one coordinate or perform either complete floor bootstrap.

Native evidence for exact `d9771b1b`: CMake configure took 0.25 s /
28.02 MiB, serial Release build 12.11 s / 1,342.83 MiB, and locked
offline Rust 1.85.1 Release build (`-j1`) 45.68 s / 851.92 MiB.
RSS is sampled Darwin process-group RSS.

| Arm | Wall time | Peak RSS | Authenticated rotation rows | Issued switch rows | Peak allocated fixture bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Public signed effects, including one-sign parity | 11.89 s | 35.53 MiB | 36 | 0 | 262,144 |
| Actual-key positive | 26.28 s | 1,162.64 MiB | 8 | 13,894 | 419,635,200 |
| Final rotation row fault | 1.80 s | 1,161.12 MiB | 7 | 0 | 335,847,424 |
| Final consumed switch row fault | 26.11 s | 1,161.73 MiB | 8 | 13,901 | 419,622,912 |

The positive arm matched all 4,096 accumulator coefficients, 2,049
extracted words and 1,306 Q25 return words before the sole client opening
passed the private ±2,048 gate. Rotation row 7 was refused after seven
verified reads, before switch-row issuance. Switch ordinal 444,288 was
refused after 13,900 authenticated reads. Both faults exited 1 with empty
stdout and withheld the terminal frame and opening.

Each actual-key arm used a 10,622 B Q25 frame and 294,912 B client ring
material, including 262,144 B of rotation rows. The forward bundle was
335,576,068 B logical. For positive and late switch fault, respectively,
raw switch traffic was 145,220,088 B and 145,293,252 B; logical packed
bytes were 79,390,316 B and 79,430,314 B; ordinal/tag payloads were
500,184 B and 500,436 B. Sampled peak packed allocations were 84,049,920 B
and 84,037,632 B. The fault arms returned no terminal frame.

All roles, fixtures, builds and detached source retired. All 355 installed
OpenFHE pins matched; pressure stayed normal and swapouts stayed at
92,303,281. Logs: `target/rosetta-two-sign-native.aq1y__34/`.

### Generated 32-coordinate actual-key rotation throughput

`--rotation-batch` uses slot 1 and coordinates 0–31 of its bound Q25
export. One client ring key encrypts both ternary indicators at every
coordinate, including zero projected shifts. The client streams four
rows per indicator through the existing pinned sampler and retires
before evaluation. A fresh frame binding and distinct batch domain
fix coordinate, polarity and row order. The launcher seals one row at
a time into the immutable positioned backing. The native evaluator
applies both products from the same pre-update digits and carries one
accumulator across all 32 steps.

The independent Python transform compares all 4,096 final accumulator
coefficients and 2,049 extraction words, with schoolbook checks at
coordinates 0 and 31. No key switch, ciphertext return, accuracy
check or client opening occurs. The fault corrupts row 255 after
tagging and requires refusal after 255 authenticated reads, with
empty native and wrapper stdout.

Expected volumes per arm: 256 rows / 8,388,608 B of positioned backing,
8,192 B of row tags, and 8,421,384 B on the client material pipe
(backing, 32,768 B accumulator and eight-byte aggregate sampler timer).
The export adds 10,622 B. Producer draws 524,288 uniform and as many
Gaussian coefficients for rows, plus 2,048 of each for the accumulator;
row construction holds one four-row indicator at a time. The oracle
reads one indicator at a time except at the two schoolbook checkpoints,
where it holds one coordinate. The fixture reports measured backing
and bundle logical/allocated bytes before cleanup. The outer run must
sample process-group RSS and live fixture allocation; logical volume
does not substitute for either measurement.

After a separate native START, use the same pinned builds and resource
preflight as above: normal pressure, free headroom/disk, unchanged
swapouts, 180 s and 3 GiB group RSS per arm, 1 GiB forward bundle plus
bounded backing. If preflight refuses, stop without widening limits.
Report setup, native `RGSWEncrypt` time, backing hash/write, overlapped
staging wall time (includes coefficient conversion and pipe), client
retirement, evaluator, independent oracle and fixture cleanup. The
aggregate sampler timer is generated benchmarking telemetry, outside
any real-secret timing or security claim.

```sh
(
.venv/bin/python -m benchmarks.research.rosetta_opaque_branch \
  --native "$BIN" --rotation "$ROTATION" --rotation-batch \
  >target/rosetta-batch-positive.stdout 2>target/rosetta-batch-positive.stderr || exit 1
grep -F '4096 exact accumulator and 2049 extraction words; no return or opening' \
  target/rosetta-batch-positive.stdout || exit 1
.venv/bin/python -m benchmarks.research.rosetta_opaque_branch \
  --native "$BIN" --rotation "$ROTATION" --rotation-batch --late-row \
  >target/rosetta-batch-late.stdout 2>target/rosetta-batch-late.stderr
test "$?" -eq 1 && test ! -s target/rosetta-batch-late.stdout || exit 1
grep -F 'ordinal 255 after 255 verified reads; no output or opening' \
  target/rosetta-batch-late.stderr || exit 1
)
```

Lightweight mock positive/fault checks exercised the full 8 MiB stream,
binding, read-only backing, exact oracle and pre-evaluation client
retirement. The positive mock oracle took 5.98 s using zero rows.
That does not measure genuine sampling or native evaluation.

Native evidence for exact `fb120e6e`: serial CMake 3.31.10 configure
and Release build took 0.25 s / 53.81 MiB and 12.01 s / 1,287.34 MiB.
Rust 1.85.1 Release (`--locked --offline -j1`) took 43.87 s /
870.38 MiB. RSS is sampled Darwin process-group RSS.

| Phase | Positive | Late row |
| --- | ---: | ---: |
| Total wall time | 13.94 s | 1.97 s |
| Setup and forward export | 1.953 s | 1.686 s |
| Native `RGSWEncrypt` | 0.032 s | 0.032 s |
| Backing hash/write | 0.005 s | 0.005 s |
| Overlapped staging | 0.043 s | 0.040 s |
| Client retirement | 0.008 s | 0.006 s |
| Native evaluator | 0.426 s | 0.176 s |
| Independent oracle | 11.411 s | skipped |
| Fixture cleanup | 0.006 s | 0.004 s |
| Peak sampled group RSS | 1,163.25 MiB | 1,162.67 MiB |

The positive arm authenticated all 256 rows and matched 4,096
accumulator coefficients and 2,049 extraction words, including the
independent early/late schoolbook checks. The late arm fetched the
final row but refused ordinal 255 after 255 authenticated reads; exit
1, empty stdout. Neither arm returned a terminal ciphertext or opened
a phase.

Both arms measured 10,622 B export, 8,421,384 B client pipe and
8,192 B row tags. Each fetched 8,388,608 B from a backing of the same
logical and allocated size. Forward bundle: 335,576,068 B logical /
335,585,280 B allocated. Peak sampled total fixture allocation was
343,973,888 B per arm. All roles retired; builds and detached checkout
were removed in 0.93 s including rehash. All 355 OpenFHE install
pins matched. Pressure stayed normal and swapouts stayed at
92,303,281. Logs: `target/rosetta-batch-native.5c_flymm/`.

### Full-coordinate actual-key rotation: native pass

The separate `--full-rotation-batch` mode extends the same rotation to
all 1,305 Q25 mask lanes, including zero shifts. The original forward
and ring keys stay with the client. The evaluator gets both indicators
per coordinate in a fresh, full-width domain, in coordinate/polarity/row
order. The client holds one four-row indicator and retires before
evaluation. The evaluator holds one accumulator, pre-update digits and
one positioned row at a time. There is no dense key object. The
independent oracle checks every final accumulator and extraction word
and compares transform vs. schoolbook at coordinates 0 and 1,304.
Neither arm returns a terminal ciphertext or opens a phase.

| Full-width inventory | Bytes / work |
| --- | ---: |
| Rotation image and evaluator fetch | 10,440 rows / 342,097,920 B (326.25 MiB) |
| Client pipe including encrypted accumulator and timer | 342,130,696 B |
| Row-tag payload | 334,080 B |
| Q25 export | 10,622 B |
| Oracle backing reread (positive only) | 342,097,920 B |
| Producer row sampling | 21,381,120 uniform and as many Gaussian coefficients, plus 2,048 each for the accumulator |
| Evaluator transforms | 31,320 NTTs |

The backing itself accounts for 1,026,293,760 B of logical
write/read traffic in the positive arm (one write and two reads) and
684,195,840 B in the late arm (one write and one read). Client pipe
bytes and bundle traffic are separate; logical reads are not
physical disk I/O.

Using the 32-coordinate bundle and allocation measurements, the
bundle and full rotation backing would coexist at **677,683,200 B
(646.29 MiB)** allocated if the complete backing allocates one-to-one
as the 32-coordinate file did. This is a forecast, not an APFS
measurement at full extent. Provision for the full working set in
page cache as well as sampled process-group RSS: 3 GiB process cap
plus 646.29 MiB warm cache is about **3.63 GiB** of host headroom
before other activity (hold disk and cache estimates separately).
No streaming credit is taken for eviction. Live group RSS for the
full arm remains unmeasured; the 32-coordinate peak was 1,163.25 MiB.

| Positive phase | Full-width planning charge |
| --- | ---: |
| Setup, forward export, retirement and cleanup | 4.00 s fixed |
| Overlapped staging (includes sampler and backing hash/write) | 2.63 s |
| Evaluator | 26.06 s |
| Python transforms, streamed decode and accumulator updates | 101.95 s |
| Two schoolbook checkpoints | 11.00 s fixed |
| Total | **145.64 s of 180 s (34.36 s margin)** |

The former estimate was 185.07 s. The independent Python comparator
now uses fixed bit reversal, stage twiddles and twists and transforms
each coordinate's four pre-update digits once for both products.
Both schoolbook checkpoints still use the original independent
diagonal convolution.

Dense Python calibration used the ordinary `batch_reference` reader
over 8 MiB of public generated coefficients: `Random(891).randrange(Q)`
for each word, two polynomials for the initial accumulator followed
by 16 per coordinate, little-endian u64, shifts `(191*i + 9) % 4096`
for 32 coordinates. Timing `reference_step` / `transformed_step`
separately from the schoolbook calls gave 3.109 s transform/update and
8.059 s schoolbook on the legacy comparator (`7d339f73`). Three
optimized passes measured 1.706–1.884 s transform/update including
streamed decode, and 7.795–8.343 s schoolbook. All four passes matched
every accumulator and extraction byte (combined SHA-256
`6a4a73db31529101d6451bea97dc7e2e39f7359bceb3aaeae85117391d8f820d`).
The pinned public external product, signed-effect controls and sparse
first-floor reference also passed.

The new quote rounds the slowest optimized transform/update up to
2.50 s per 32 coordinates and the two schoolbook checks up to 11 s
total. It adds 50% to the measured native staging and evaluator
slopes and uses 4 s for setup/retirement/cleanup. This is a planning
estimate; full-size timing, group RSS and allocation remain unmeasured.
The fault arm skips the oracle, so the positive arm governs admission.

After a separate native START, use the same pinned builds, normal
pressure, unchanged swapouts, disk/cache headroom above and the
existing 180 s / 3 GiB limits. Stop if preflight refuses; otherwise
run each arm once. Positive must match all 4,096/2,049 words; the
fault must name ordinal **10,439 after 10,439 authenticated reads**
and exit 1 with empty stdout.

```sh
.venv/bin/python -m benchmarks.research.rosetta_opaque_branch \
  --native "$BIN" --rotation "$ROTATION" --full-rotation-batch
.venv/bin/python -m benchmarks.research.rosetta_opaque_branch \
  --native "$BIN" --rotation "$ROTATION" --full-rotation-batch --late-row
```

The 32-coordinate command and domain remain unchanged. Lightweight
mock checks verified both row counts, domain bindings, final-row
mutation and over-budget preflight refusal without staging key files.

Native evidence for exact `5adb6e97`: CMake 3.31.10 configure took
0.25 s / 46.77 MiB, serial Release build 12.00 s / 1,353.86 MiB,
and Rust 1.85.1 Release (`--locked --offline -j1`) 44.59 s /
857.62 MiB. RSS is sampled Darwin process-group RSS.

| Phase | Positive | Late row |
| --- | ---: | ---: |
| Total wall time | 96.16 s | 10.15 s |
| Setup and forward export | 2.020 s | 1.648 s |
| Native `RGSWEncrypt` | 1.290 s | 1.317 s |
| Backing hash/write | 0.262 s | 0.244 s |
| Overlapped staging | 1.588 s | 1.585 s |
| Client retirement | 0.011 s | 0.006 s |
| Native evaluator | 7.082 s | 6.816 s |
| Independent oracle | 85.342 s | skipped |
| Fixture cleanup | 0.012 s | 0.023 s |
| Peak sampled group RSS | 1,164.19 MiB | 1,161.73 MiB |

All 10,440 rows authenticated in the positive arm. The independent
oracle matched all 4,096 accumulator coefficients and 2,049
extraction words, with schoolbook parity at coordinates 0 and 1,304.
The fault fetched ordinal 10,439 and rejected it after 10,439
authenticated reads; exit 1 with empty stdout. Each client retired
before evaluation. No phase opening or switched ciphertext return.

Both arms measured 10,622 B export, 342,130,696 B client pipe,
334,080 B row tags and 342,097,920 B logical backing and evaluator
fetch. The bundle was 335,576,068 B logical / 335,585,280 B
allocated. The rotation backing allocated 346,292,224 B positive
and 349,962,240 B late; peak total fixture allocation was
681,877,504 B and 685,547,520 B respectively. For future budgeting,
charge at least the observed peak fixture allocation for cache
overlap; actual file-cache residency was not measured.

Pre-arm free-plus-inactive memory was 12,329,713,664 B and
12,702,810,112 B against the 3,898,908,672 B cap-plus-cache quote;
free disk exceeded 36 GB. Pressure stayed normal and swapouts stayed
at 92,303,281. All 355 install pins matched. Process groups were empty
after each arm; fixtures, detached source and disposable builds were
removed. Final teardown took 0.72 s including rehash.
Logs: `target/rosetta-full-rotation-native.5nofrlt5/`.

### Full-coordinate rotation with one opaque same-key return

`--full-rotation-return` uses the same 10,440-row full rotation,
independent transform, both schoolbook checkpoints and exact
extraction. The isolated client keeps the original forward and ring
keys while waiting for the accepted extraction; the evaluator has
neither key. The launcher closes and unlinks the rotation backing
before asking that client to issue the complete selected radix-32 row
set once. It binds the compact rows to the verified rotation request
and extraction under a distinct composition domain. After issuance
the owner retires without accepting a terminal frame. The launcher
authenticates the consumed rows and checks all 1,306 internal Q25
words against the independent raw-row oracle before reporting parity.
Neither arm opens any phase or publishes ciphertext bytes.

**Private terminal envelope is not qualified.** For this generated
LUT, the exact index uses the projected body plus 128 minus the
signed-mask inner product modulo 4,096; 4,096 divides Q25, so this
projection introduces no new rounding. Let \(w_F=\|s_F\|_1\) and
\(w_R=\|s_R\|_1\) for the actual ternary forward and ring keys. The
pinned Peikert tables at sigma 3.19 have support \(\pm39\). The
retained digits and the omitted centered low digit have absolute
bound \(H=2^{17}\). A conservative constant-phase bound in ring units
is

```
E_ring = 39 + 1305 * 4 * (4 * 2048 * H * 39) + 2 * w_F * H * (1 + w_R)
```

The first term is initial accumulator noise. Each branch has four
noise convolutions of length 2,048; the factor four outside the
parentheses covers both signed branches and the norm of each
monomial-minus-identity. Only nonzero key coefficients select a
gadget contribution, so the omitted-digit error is charged over
the actual signed support, bounded by the ring-key norm. The
successive ideal rotations preserve the coefficient infinity norm.
Converting to Q25 adds at most
`(1 + w_R + 39 * 14_336)/1024 + (1 + w_F)/2 + 1/2`
for binary64 Q-to-Q35 conversion (at most one cell per word), KSK
draws (one per selected row), exact Q35-to-Q25 half-up conversion,
and rounding the ideal. At maximum ternary support this gives
**409,668 Q25 units**, already far beyond the generated LUT's
approximately 1,024-unit sign margin. This calculation compares to
the LUT on the exported sample, before any CKKS semantic error.
No tighter predeclared bound is established by the partial probe or
by exact ciphertext-word parity. This packet therefore deliberately
uses the opaque gate only.

**Per-arm quote:** 96.16 s measured full rotation plus 26.28 s
measured two-sign same-key return, charging the latter in full
despite repeated setup and rotation. With 25% margin the quote is
**153.05 s** against the unchanged 180 s. The owner stays live
through the oracle and until KSK issuance; the new overlap and
full-composition RSS remain unmeasured. Enforce 3 GiB group RSS
and measure backing retirement, KSK staging, owner retirement and
KSK verification separately. The fault arm still executes the
whole rotation and nearly all KSK verification.

Rotation reads 342,097,920 B (plus a full oracle reread); KSK adds
at most 14,336 rows, 149,839,879 B on the pipe including the marker,
81,915,904 B logical packed backing and 516,096 B of ordinal/tag
payload. Rotation and KSK files do not coexist, but conservatively
charge **768 MiB** for cache overlap (measured peak 685,547,520 B
rotation-phase fixture allocation including bundle, plus the full
KSK backing and rounding allowance). Require at least **3.75 GiB**
free plus inactive memory for that cache budget and the RSS cap,
normal pressure, unchanged swapouts and disk headroom for builds
and live fixture allocation. Cache residency remains unmeasured.

After a separate native START under the same pinned builds, run each
arm once; stop for any unexpected failure. Check full rotation parity
on both arms. The fault must reject the independently derived final
consumed KSK ordinal after exactly `issued_count - 1` authenticated
reads, exit 1, and leave stdout empty.

```sh
(
.venv/bin/python -m benchmarks.research.rosetta_opaque_branch \
  --native "$BIN" --rotation "$ROTATION" --full-rotation-return \
  >target/rosetta-composed-positive.stdout 2>target/rosetta-composed-positive.stderr || exit 1
grep -F '1306 exact Q25 words; no opening or output ciphertext' \
  target/rosetta-composed-positive.stdout || exit 1
.venv/bin/python -m benchmarks.research.rosetta_opaque_branch \
  --native "$BIN" --rotation "$ROTATION" --full-rotation-return --late-ksk \
  >target/rosetta-composed-late.stdout 2>target/rosetta-composed-late.stderr
test "$?" -eq 1 && test ! -s target/rosetta-composed-late.stdout || exit 1
grep -F 'authenticated reads; no terminal output or opening' target/rosetta-composed-late.stderr || exit 1
)
```

Native evidence for exact `40c8580d`: pinned CMake configure took
0.23 s / 82.81 MiB sampled group RSS, serial Release build
12.00 s / 1,368.42 MiB, and Rust 1.85.1 Release
(`--locked --offline -j1`) 44.14 s / 872.98 MiB. Both arms
authenticated all 10,440 rotation rows and matched all 4,096
accumulator and 2,049 extraction words, with independent schoolbook
checks at coordinates 0 and 1,304. The positive arm authenticated
13,886 KSK rows and matched all 1,306 Q25 words. The fault rejected
the final consumed ordinal 444,205 after 13,899 of 13,900 rows
authenticated, exiting 1 with empty stdout. Neither arm opened a
phase or published ciphertext.

| Phase or measurement | Positive | Late KSK |
| --- | ---: | ---: |
| Total wall time | 112.97 s | 115.42 s |
| Setup and forward export | 1.983 s | 1.621 s |
| Native rotation-row sampling | 1.266 s | 1.328 s |
| Rotation backing hash/write | 0.243 s | 0.249 s |
| Overlapped rotation staging | 1.538 s | 1.604 s |
| Native rotation evaluator | 7.087 s | 6.933 s |
| Independent rotation oracle | 82.635 s | 85.316 s |
| Rotation backing retirement | 0.010 s | 0.007 s |
| KSK issuance/staging | 14.389 s | 14.488 s |
| Owner retirement | 0.008 s | 0.005 s |
| KSK verification | 5.232 s | 5.383 s |
| Fixture cleanup | 0.007 s | 0.005 s |
| Peak Darwin sampled group RSS | 1,164.36 MiB | 1,160.62 MiB |
| Peak sampled RSS with KSK backing present | 609,189,888 B | 606,158,848 B |
| Rotation backing allocated | 357,171,200 B | 349,437,952 B |
| Peak rotation-phase fixture allocation | 692,756,480 B | 685,023,232 B |
| KSK pipe bytes including marker | 145,136,479 B | 145,282,807 B |
| KSK logical backing / fetched | 79,344,604 B | 79,424,600 B |
| KSK backing allocated | 84,176,896 B | 84,058,112 B |
| KSK ordinal/tag payload | 499,896 B | 500,400 B |
| Peak KSK-phase fixture allocation | 419,762,176 B | 419,643,392 B |

Both arms measured a 10,622 B export, 342,130,696 B client rotation
pipe, 334,080 B rotation row tags, and 342,097,920 B of logical
rotation backing and evaluator reads. The forward bundle measured
335,576,068 B logical / 335,585,280 B allocated. Backing staging
was sequential: rotation backing was unlinked before KSK issuance,
and no sample saw both files. File-cache residency was not measured.
The owner retired after one issuance, before KSK verification.

Pre-arm free plus inactive memory was 12,191,203,328 B and
12,611,731,456 B against the 4,026,531,840 B cap-plus-cache
requirement; free disk exceeded 36 GB. Pressure stayed normal and
swapouts stayed at 92,303,281. All roles exited, all 355 installed
OpenFHE pins matched, and detached source, fixtures and disposable
builds were removed. Final teardown including rehash took 0.37 s.
Logs: `target/rosetta-composed-native._4s309am/`.

### Independent CRT verification arm

`--full-rotation-return --crt-verifier "$CRT"` opts into the independent
C++17 comparator. The default still uses Python NTT. Both processes
receive the same shifts and original accumulator; the evaluator uses its
existing SHA-256 row checks and retires before the comparator starts. The
comparator opens the same staged file read-only, streams all 10,440 rows,
and checks exact EOF on the backing and its control pipe. Its separate
CRC-32 tags detect fixture corruption only. The unchanged first/last
schoolbook calculations read from that same file. Only after exact
4,096+2,049 word parity and both subprocesses have retired does the
harness unlink the rotation file and request KSK issuance. The independent
1,306-word KSK return check is unchanged.

The CRT pipe carries **85,000 B** (32 B header, 10,440 B shifts,
32,768 B accumulator and 41,760 B CRCs). CRT rereads **342,097,920 B**,
endpoint checks read **524,288 B**, and the comparator produces
**114,696 B** internally. There is no second row file. CRC calculation
runs inside rotation staging; measure its cost there against the
prior staging time. Conservatively charge the entire **15.822 s**
standalone oracle calibration, plus **5 s** for integration, and apply
25% margin to that plus the observed **30.335 s** non-oracle part of
the positive arm: **63.95 s** against **180 s**. This is a quote;
new execution has not been measured.

The prior composed arm peaked at 1,164.36 MiB sampled group RSS, and
the standalone full comparator at 2,359,296 B comparator-only RSS.
They are separate measurements. The retained comparator transcript and
pipe are bounded; comparator/evaluator working sets do not overlap.
Keep **3 GiB** sampled aggregate RSS and the existing **768 MiB** cache
overlap allowance (at least **3.75 GiB** free+inactive). Monitor normal
pressure, disk headroom and zero swapout growth through cleanup.

After a separate START, build the pinned OpenFHE and Rust probes above
from the exact clean commit, with disposable outputs. Separately build
the independent comparator with the same CMake binary:

```sh
"$CMAKE" -S benchmarks/native/rosetta_exact_oracle -B "$CRT_BUILD" -DCMAKE_BUILD_TYPE=Release
"$CMAKE" --build "$CRT_BUILD" --target pllm_rosetta_exact_oracle --parallel 1
CRT="$CRT_BUILD/pllm_rosetta_exact_oracle"
```

Run once each, stopping on unexpected failure:

```sh
(
run_crt() {
  .venv/bin/python -m benchmarks.research.rosetta_opaque_branch \
    --native "$BIN" --rotation "$ROTATION" --full-rotation-return --crt-verifier "$CRT" "$@"
}
run_crt >target/rosetta-crt-positive.stdout 2>target/rosetta-crt-positive.stderr || exit 1
grep -F '1306 exact Q25 words; no opening or output ciphertext' target/rosetta-crt-positive.stdout || exit 1
for fault in malformed late-crc; do
  run_crt --crt-fault "$fault" >"target/rosetta-crt-$fault.stdout" 2>"target/rosetta-crt-$fault.stderr"
  test "$?" -eq 1 && test ! -s "target/rosetta-crt-$fault.stdout" || exit 1
  grep -F "verified CRT $fault refusal:" "target/rosetta-crt-$fault.stderr" || exit 1
done
run_crt --late-ksk >target/rosetta-crt-late-ksk.stdout 2>target/rosetta-crt-late-ksk.stderr
test "$?" -eq 1 && test ! -s target/rosetta-crt-late-ksk.stdout || exit 1
grep -F 'authenticated reads; no terminal output or opening' target/rosetta-crt-late-ksk.stderr
)
```

The malformed arm rejects the geometry before reading rows; the CRC
arm rejects row 10,439. Neither can reach KSK issuance. The late KSK
arm must reach rotation parity and reject the final consumed ordinal
after `issued_count - 1` authenticated rows. Measure each arm's total
wall, sampled group and comparator RSS, phase latencies, scratch
allocation, and role and backing retirement. Compare positive wall
against **112.97 s** and oracle time against **82.635 s** from the
existing positive arm. No arm opens a phase or publishes ciphertext.

Native result at exact `c0bbce43a8e1d21fe47ef770bc5a1bed8a01d9c7`: CMake
3.31.10 / AppleClang 21 serial Release builds took 12.372 s (OpenFHE
probe) and 0.735 s (CRT). Rust 1.85.1 locked offline `-j1` Release
build took 45.441 s. Each arm ran once.

| Measurement | Positive | Malformed CRT | Late CRC | Late KSK |
| --- | ---: | ---: | ---: | ---: |
| Wall | 42.806 s | 10.195 s | 13.006 s | 42.560 s |
| Overlapped rotation staging | 1.627 s | — | — | 1.660 s |
| Rotation evaluator | 6.999 s | — | — | 6.847 s |
| CRT including handoff and I/O | 3.047 s | 0.003 s | 2.879 s | 2.913 s |
| Endpoint schoolbook including reads | 8.952 s | — | — | 8.803 s |
| Rotation backing unlink | 0.009 s | — | — | 0.004 s |
| KSK issuance/staging | 14.676 s | — | — | 14.982 s |
| Owner retirement | 0.007 s | — | — | 0.006 s |
| KSK verification | 5.414 s | — | — | 5.561 s |
| Peak sampled Darwin group RSS | 1,221,574,656 B | 1,218,543,616 B | 1,218,101,248 B | 1,218,641,920 B |
| Peak sampled CRT-only RSS | 2,408,448 B | Too brief to sample | 2,408,448 B | 2,408,448 B |
| Peak fixture allocation | 680,042,496 B | 680,173,568 B | 687,644,672 B | 677,814,272 B |
| Rotation backing allocation | 344,457,216 B | 344,588,288 B | 352,059,392 B | 342,228,992 B |
| KSK backing allocation | 83,959,808 B | — | — | 84,910,080 B |

The positive arm authenticated 10,440 rotation rows and matched all
4,096 accumulator, 2,049 extraction and 1,306 Q25 return words. Both
schoolbook checks passed. Wall time fell from 112.97 s to **42.806 s**
(2.64× faster); independent rotation verification fell from 82.635 s
to **11.999 s**. Rotation and CRT each read 342,097,920 B from the
same backing; endpoint checks read 524,288 B. Positive and late KSK
each used an 85,000 B CRT request and 114,696 B internal transcript.
The positive KSK path issued 13,888 rows: 145,157,383 B client pipe
traffic, 79,356,032 B read from packed backing, and 499,968 B in
ordinal/tag payload.

Malformed geometry and CRC corruption at row 10,439 each refused with
empty CRT stdout and no KSK issuance. Final consumed KSK ordinal
444,233 refused after 13,860 of 13,861 issued rows authenticated.
All three fault arms exited 1 with empty public stdout. No arm opened
a phase or published ciphertext. No sampled overlap of rotation
and KSK backings or of evaluator and comparator. Fixture allocation
was measured; file-cache residency was not.

Pre-arm free plus inactive memory exceeded 12.4 GB and free disk
exceeded 35.6 GB. Pressure stayed normal, swapouts stayed at
92,303,281, all processes and fixtures retired, and all 355 installed
OpenFHE pins matched. Build retirement, detached checkout removal,
and pin recheck took 0.450 s.
Logs: `target/rosetta-crt-composed-native.50fo0gqw/`.

## Pinned finite sampler table check

This opt-in diagnostic calls the installed OpenFHE 1.6.1 static archive's
out-of-line `BinFHEContext::GenerateBinFHEContext` for the serial STD128/GINX
Q25 profile. It reads the actual stored zero mass and all 39 inversion
thresholds for each sigma=3.19 sampler (LWE, KSK, ring) as exact hexadecimal
doubles. It never invokes a sampler or generates a key.

```sh
build=$(mktemp -d "$PWD/target/rosetta-sampler-table.XXXXXXXX")
cmake -S benchmarks/native/openfhe_rosetta -B "$build" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=arm64 \
  -DCMAKE_OSX_SYSROOT="$(xcrun --show-sdk-path)" \
  -DOpenFHE_DIR="$PWD/target/openfhe-v1.6.1/install/lib/OpenFHE"
cmake --build "$build" --target pllm_openfhe_sampler_table --parallel 1
"$build/pllm_openfhe_sampler_table" > "$build/tables.hex" &&
  python3 -m benchmarks.research.rosetta_sampler_table < "$build/tables.hex"
rm -r "$build"
```

Verified with AppleClang 21.0.0, macOS 27.2 SDK and macOS 27.2.1
(`26B131`). The diagnostic object referenced the external context constructor
and contained no sampler initialization or `SetStd` definitions. The table
stdout SHA-256 was
`a8a268a8befe2d7a852e2ef64b2a4891ddeb9f3e0f0538696d335b9a502995db`.
Serial `libOPENFHEbinfhe_static.a` SHA-256:
`f721d786aec236cffbf7bf1a6f1954c86ac95d2e5c36eca8bd306d9fb27d30f3`;
`libOPENFHEcore_static.a`:
`fa03ad534192711b791ecb8d850354c95782b6797d585f87f3e133fae3fc15ce`.
The probe took 0.36 s and 70,352,896 B peak RSS. All 355 install files
matched, the disposable build retired, pressure stayed normal, and swapouts
were unchanged.

The checker uses rational alternating-series intervals and outward dyadic
rounding. All 120 stored values were within \(7.501\times10^{-17}\) of
their ideal counterparts. For independent uniform 32-bit engine words,
couple libc++'s two-word binary64 uniform draw to a continuous uniform in
the same \(2^{-64}\) cell. Including inversion arithmetic, decision displacement
is below \(2^{-51}\). At most 80 signed boundaries give disagreement below
\(2^{-43}\). The continuous inversion law at the observed thresholds is
symmetric. Mapping inversion exceptions to zero for moments bounds the
finite-law mean by \(78\cdot2^{-43}\) and variance by **10.176100001**;
such exceptions still fail closed during evaluation. The predictable-weight
drift is below \(9.271\times10^{-8}\) Q25 code, so **\(B_1=833\)** and the
strict **190 accepted / 191 refused** decisions hold under this model.
This closes the stored-table variance check. Actual BLAKE2Xb stream behavior
conditional on earlier epoch history remains outside the bound.

## Generated opaque two-bootstrap gate

Source and packet definition only. The standalone owner generates one ternary
forward key and one fixed-family Q25 input (nominal `2944 + 4096*17`, residual
`+190`, uniform masks). It privately checks the actual phase and forward
norm before emitting the internal input. Beta is added once. Both stages
share this owner; each draws one fresh ring key, checks norm ≤1500, and
refuses without a redraw. The two LUTs and subtractions follow the standalone
`rosetta_guarded_q25` reference. No CKKS artifact is created.

The trusted launcher and owner bind the session/key handle, epoch, LUT,
predecessor return and exact input on a private, consuming pipe. Evaluator SHA
tags bind those inputs, the accumulator, shifts and canonical rotation
ordinals; the second request also commits to the first verified transcript.
Each epoch verifies the same backing with the independent CRT oracle and both
schoolbook checkpoints. Evaluator, CRT and rotation backing retire before
selected-row issuance. The ring key retires before selected-row verification;
the compact KSK backing is unlinked and its reader closed before a verified
return can advance the owner. The launcher compares all final subtraction
words over the private pipe and waits for owner exit. No ciphertext is
published and no phase after ingress is opened. Trust is in the launcher
and local pipe custody; these are not cryptographic proofs to an untrusted
owner or verifier.

Use the pinned serial Release OpenFHE, CRT and locked offline Rust build
commands above, from a clean isolated checkout and only after native START.
Use normal process-group supervision through cleanup: 180 s wall and 3 GiB
sampled aggregate RSS per arm, normal pressure, no swapout growth. Run once
each, stopping on any unexpected outcome:

```sh
(
run_guarded() {
  .venv/bin/python -m benchmarks.research.rosetta_guarded_composition \
    --native "$BIN" --rotation "$ROTATION" --crt-verifier "$CRT" "$@"
}
run_guarded >target/rosetta-guarded-positive.stdout 2>target/rosetta-guarded-positive.stderr || exit 1
grep -Fx 'guarded opaque two-PBS exact-word gate passed; no opening or ciphertext publication' \
  target/rosetta-guarded-positive.stdout || exit 1
for fault in predecessor replay late-ksk; do
  run_guarded --fault "$fault" >"target/rosetta-guarded-$fault.stdout" 2>"target/rosetta-guarded-$fault.stderr"
  test "$?" -eq 1 && test ! -s "target/rosetta-guarded-$fault.stdout" || exit 1
  case "$fault" in
    late-ksk) needle='authenticated reads; no opening or publication' ;;
    *) needle="verified epoch-2 $fault refusal before sampling" ;;
  esac
  grep -F "$needle" "target/rosetta-guarded-$fault.stderr" || exit 1
done
)
```

Positive: per epoch, exactly 10,440 rotation rows, 4,096 accumulator words,
2,049 extraction words and all 1,306 switched words. The predecessor and
replay faults stop before epoch-two row issuance. The late fault must reject
the final consumed epoch-two KSK row after `issued_count - 1` authenticated
reads. Record phase times, actual disk allocation and process-group RSS;
check that no backing, worker, or disposable build survives the packet.

The quote is **122.02 s** (`1.25 × (2 × 42.806 s + 12 s)`), with no speed
credit for dropping the CKKS bundle. Each stage streams 342,097,920 B
rotation backing and at most 81,915,904 B KSK backing. CRT rereads the same
rotation file, receives 85,000 B of controls and rereads 524,288 B for
schoolbook checks. The two files have disjoint lifetimes. Cumulative logical
bytes written across the two epochs are at most 848,027,648 B. That alone
exceeds the single-stage 768 MiB cache quote, so preflight separately charges
**864 MiB** of host cache (including allocation margin), with **3.844 GiB**
free+inactive required alongside the unchanged 3 GiB RSS cap. No page-cache
reclamation is assumed. Both the quote and actual cache/role behavior need
native validation. \(B_1=833\) remains conditional on the ideal sampler
model; the actual PRNG/history guarantee, terminal accuracy and trained CKKS
ingress remain unqualified.

Native result at exact `b32e9bdb97c8cff20d71d39c891439b08d0a3223`: all four
arms produced their expected outcomes on the first attempt. Serial Release
builds took 11.723 s (OpenFHE probe), 0.770 s (CRT), and 43.794 s (Rust
1.85.1, locked/offline `-j1`), excluding CMake configure.

| Arm | Wall (s) | Peak sampled group RSS (B) | Peak sampled live backing allocation (B) | Result |
| --- | ---: | ---: | ---: | --- |
| Positive | 76.470 | 117,276,672 | 357,302,272 | Both epochs and final private word comparison passed |
| Substituted predecessor | 37.650 | 112,394,240 | 350,224,384 | Refused before epoch-two sampling |
| Cross-epoch replay | 38.058 | 112,164,864 | 351,928,320 | Refused before epoch-two sampling |
| Late epoch-two KSK | 76.259 | 117,374,976 | 349,044,736 | Refused ordinal 444,345 after 13,874 of 13,875 reads authenticated |

| Arm / epoch | Rotation sampling (s) | Evaluator (s) | CRT incl. I/O (s) | Schoolbook (s) | Epoch wall (s) | KSK rows | Rotation / KSK allocated (B) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Positive / 1 | 1.249 | 7.132 | 2.972 | 7.802 | 38.166 | 13,910 | 356,122,624 / 84,414,464 |
| Positive / 2 | 1.249 | 6.902 | 2.703 | 7.979 | 37.788 | 13,859 | 357,302,272 / 84,381,696 |
| Predecessor / 1 | 1.251 | 6.770 | 2.726 | 7.887 | 37.468 | 13,848 | 350,224,384 / 84,393,984 |
| Replay / 1 | 1.252 | 6.837 | 2.703 | 8.041 | 37.860 | 13,915 | 351,928,320 / 84,336,640 |
| Late KSK / 1 | 1.252 | 6.805 | 2.706 | 8.038 | 37.990 | 13,882 | 348,192,768 / 84,283,392 |
| Late KSK / 2 | 1.262 | 6.737 | 2.692 | 8.193 | 38.090 | 13,875 | 349,044,736 / 84,385,792 |

Each reached epoch passed the gated rotation checks over 10,440 authenticated
rows, 4,096 accumulator words, and 2,049 extraction words. Each successful
KSK return matched all 1,306 Q25 words. The positive used one forward owner
through ingress admission and both norm-checked ring draws, with no redraw
path. Evaluator/CRT exit and rotation unlink preceded KSK issuance; ring
retirement and KSK reader closure preceded a verified transition. All three
faults exited 1 with empty public stdout and no private terminal frame. No
arm opened a post-ingress phase or published ciphertext.

Each reached epoch wrote 342,097,920 logical rotation bytes and used
5,714 packed bytes and 10,452 sampler pipe bytes per KSK row (plus a 7-byte
issuance marker). The positive arm wrote 842,867,906 logical backing bytes
across both epochs. Summed observed allocations were 882,221,056 B
(841.35 MiB), within the 864 MiB charge without reclamation credit.
Host-wide sampled file-backed pages varied by at most 409,796,608 B within
an arm; this does not attribute cache residency to the run. Minimum sampled
free+inactive was 11,799,035,904 B and minimum free disk 35,277,099,008 B.
Pressure stayed normal and Darwin swapouts stayed at 92,303,281. Group RSS
covers the launcher and its native children, including the comparator
(2,408,448 B sampled comparator-only peak). No arm left a role or backing;
the detached checkout and disposable build outputs retired, and all 355
installed OpenFHE pins matched. Reference logs:
`target/rosetta-guarded-native.7eu38bv7/`.

### Opt-in generated terminal diagnostic

`--terminal-accuracy` keeps the same generated input, forward owner and two
epochs. The trusted launcher sends a one-use terminal command only after
both exact returns and backing/worker retirement checks. The owner compares
the exact final subtraction words, the epoch-two header (session, epoch/LUT,
predecessor and input) and the stored digest of the verified rotation request.
Exact EOF is required before the owner computes one private phase. A different
ciphertext with the same phase cannot pass the word comparison. The owner
independently derives the target \(17 \times 4096\) from the nominal input and
requires both centered error within ±833 inclusive and nearest Q25 grid point
equal to the target. Only fixed status is published after owner retirement
and cleanup. The default exact-word arm still has no final phase opening.

Source-only controls model ±833 acceptance, ±834 refusal, same-phase
substitution, replay, failed retirement and a late epoch-two KSK fault.
After separate native START, use the same clean checkout, serial pinned
builds, supervision and resource admission as above. Run each arm once:

```sh
(
run_diagnostic() {
  .venv/bin/python -m benchmarks.research.rosetta_guarded_composition \
    --native "$BIN" --rotation "$ROTATION" --crt-verifier "$CRT" \
    --terminal-accuracy "$@"
}
run_diagnostic >target/rosetta-diagnostic-positive.stdout 2>target/rosetta-diagnostic-positive.stderr || exit 1
test "$(cat target/rosetta-diagnostic-positive.stdout)" = \
  'guarded generated terminal diagnostic passed (centered threshold: 833)' || exit 1
test ! -s target/rosetta-diagnostic-positive.stderr || exit 1
for fault in predecessor replay late-ksk terminal-frame terminal-replay; do
  run_diagnostic --fault "$fault" >"target/rosetta-diagnostic-$fault.stdout" 2>"target/rosetta-diagnostic-$fault.stderr"
  test "$?" -eq 1 && test ! -s "target/rosetta-diagnostic-$fault.stdout" || exit 1
  test "$(cat "target/rosetta-diagnostic-$fault.stderr")" = \
    "guarded generated terminal diagnostic verified $fault refusal; no opening" || exit 1
done
)
```

Stop on any unexpected status, including private numerical refusal in the
positive arm. Keep the same 180 s deadline, 3 GiB sampled aggregate RSS cap,
and separate 864 MiB cumulative cache reserve. The final private command is
31,444 B and the success reply is 8 B; no new backing. External process-group
supervision should measure resources and retirement without collecting
private pipe contents. For comparison, the previous guarded maximum
117,374,976 B is **111.94 MiB**: the sum of Darwin `ps` RSS KiB × 1,024 for
the launcher, OpenFHE owner and Rust evaluator in one sample in epoch two.
Earlier CKKS-backed integrated CRT positive measured 1,221,574,656 B
(1,164.98 MiB) aggregate, with the CKKS role/bundle in scope; it is a
different input path. Neither RSS measurement includes host page cache.

A pass is one observed generated diagnostic under a predeclared threshold.
CKKS ingress still lacks a qualified protected phase/threshold contract:
the current slots have 128 codes of margin against a 1,414-code bound.
Actual sampler history, tail probability, security, and trained accuracy
remain unqualified.

Native attempt at exact `3e6876736e467b9c4ba1e16d862ca332a594e87d` stopped
at the first build failure. CMake 3.31.10 configured the serial Release
OpenFHE probe in 0.239 s. AppleClang rejected the build after 4.021 s:
`guarded_owner.h:102` redeclared `residual` in the same scope as the
ingress residual at line 56. No CRT/Rust build or diagnostic arm ran; no
runtime, RSS, allocation, or accuracy result was obtained. No retry was
attempted. Preflight observed 12,109,201,408 B free+inactive and
36,031,221,760 B free disk. Pressure stayed normal at the preflight and
cleanup checks, swapouts stayed at 92,303,281, and all 355 installed
OpenFHE pins matched. The detached checkout and disposable build directory
were removed. Local build logs: `target/rosetta-diagnostic-native.rxza4chy/`.

The corrected packet passed all six expected outcomes at clean detached
`0c27031330fb05accc6af2db95f867a48c8c0476`. The fix renamed only the two
residual variables and their references; the scoped diff check, 8,192-phase
Python reference and public signed-effect controls passed. Pinned serial
OpenFHE and CRT Release builds took 11.960 s and 0.746 s, respectively;
locked/offline Rust 1.85.1 `-j1` took 43.722 s.

| Arm | Exit | Wall (s) | Peak sampled group RSS (B) |
| --- | ---: | ---: | ---: |
| Positive | 0 | 76.766 | 117,211,136 |
| Substituted predecessor | 1 | 38.135 | 112,328,704 |
| Cross-epoch replay | 1 | 38.254 | 112,181,248 |
| Late epoch-two KSK corruption | 1 | 77.433 | 117,522,432 |
| Substituted terminal frame | 1 | 76.314 | 117,489,664 |
| Replayed terminal header | 1 | 76.556 | 117,211,136 |

The positive status required both genuine epochs: 10,440 authenticated
rotation rows, exact 4,096 accumulator, 2,049 extraction and 1,306 return
words per epoch, then exact final subtraction and the sole private opening.
The owner's threshold and nearest-grid checks passed; only the fixed
success line appeared, with empty stderr. Each fault exited with empty
stdout and only its fixed refusal on stderr. Predecessor and cross-epoch
replay refused before epoch-two sampling; the late KSK and both terminal
binding faults refused before opening.

Group RSS sums simultaneous launcher and native descendants, excludes host
page cache, and peaked at 112.08 MiB. Each positive rotation backing was
342,097,920 B logical; the two KSK backings were 78,784,632 B and
78,264,658 B logical. The positive arm's largest sampled live allocation
was 358,612,992 B; the sum of sampled file peaks across both epochs was
884,015,104 B (843.06 MiB), below the separately charged 864 MiB reserve.
This sum is an allocation observation, not a cache residency measurement.
The 180 s and 3 GiB limits held, free+inactive stayed above 3.844 GiB,
pressure was normal, and swapouts stayed at 92,303,281. Roles, backings,
detached checkout and disposable builds retired; all 355 installed OpenFHE
pins matched. Local logs: `target/rosetta-diagnostic-native.1xuptpcq/`.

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

### Exact-data row switch control

`pllm_openfhe_row_parity` is a separate target. It links the pinned static
OpenFHE library and calls the dense `LWEEncryptionScheme::KeySwitch` and
`SwitchCTtoqn` overloads with a `ConstLWESwitchingKey` and `qKS=2^35`.
It checks that the 32-bit fast path is ineligible and observes native
intermediate words above `UINT32_MAX`. The deterministic public fixture
uses three source and two destination mask coefficients, with the pinned
54-bit source prime, base 32, seven full digits and final modulus 4096.
No key generation, CKKS context, training checkpoint or bootstrap runs.

For 659 inputs, including every reachable row, end-of-range words and
final modulus half-ties, it compares packed and native dense arithmetic
against a direct row-sum oracle and exact integer rounding at both
modulus switches. The fixture packs rows into bytes in memory; the
Python file-backed reader and native sampler integration are separate.
The `--short-row` fault removes the final byte and selects that row
after a prior successful read. It must exit 1, leave stdout empty and
emit `short packed row read` on stderr.

Run at `8c75cb48` against the installed pin: serial build exit 0,
0.81 s, 156,598,272 B peak RSS; positive exit 0, 0.22 s, 2,244,608 B;
short-row exit 1, 0.00 s, 2,211,840 B and zero stdout bytes. All three
reported zero swaps. Logs: `target/openfhe-rosetta-row-parity/`.

At source coefficient `9007199254964224`, exact rounding emitted
`17179869184`; stock binary64 emitted `17179869185`. Full switch
outputs were exact `[1,1575,235]`, pinned `[1,1183,2175]`. The
[owned row plan](../../../docs/plans/lwe-row-storage.md#native-evidence-and-rounding-contract)
selects pinned binary64 for compatibility and keeps the exact oracle
separate. The native run is a word-arithmetic control, not a key,
resource or custody qualification for a real selector.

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

### Validation and role isolation gates

After a separately admitted key-generating slot, start with a fixed
synthetic cohort: interior denominators, values approaching 1 and 4
within the four-positive-weight domain, and points bracketing 1.5, 2
and 3 as well as their nominal CGGI boundaries at threshold minus
1/64. Use an exact rational fixture oracle for the public sum, shifted
selector bits and secant/refinement, and `w_i/sum(w)` for normalized
output. Report selector mismatches outside the admitted phase margin,
the ambiguity cases inside it, and normalized error separately.
Check both synthetic modes on the same cohort; check that terminal-only
emits exactly one ciphertext opening. For a word-level custody parity
check, reuse the same authenticated key epoch and encrypted input in a
version with isolated roles; compare ciphertext words before final
client decryption. Separate executions with fresh keys only support
numeric parity. Record towers, scale, timing, RSS and swaps alongside
error. Synthetic diagnostics cannot serve as evidence of trained
client/evaluator custody.

For trained work, start an evaluator process without secret key
handles, inherited client heap, or a decryption interface. Bind the
channel to the context/manifest digest, role, request and fresh key
epoch. Use authenticated transport for separate hosts; a local control
can use a private bounded IPC channel with explicit peer/process
ownership. Cap frames before allocating, accept each phase in order,
and reject truncated or replayed requests before publishing a response.
Transfer only encrypted input and authenticated evaluation material
to the evaluator and only the terminal ciphertext back. The client
decrypts once and computes metrics privately; no diagnostic opening can
be requested on the evaluator channel. This IPC and checkpoint binding
are not implemented by the probe.

The current [packed-row planning quote](../../../docs/plans/lwe-row-storage.md)
reserves 5.34 GiB process RSS with margin and 8.30 GiB combined host
pressure before the model. It carries the context/NTT/RNS provision,
64 MiB of CGGI monomials, 192 MiB runtime and allocator retention,
128 MiB key-build scratch and 1856 MiB evaluator/terminal scratch
from the dense quote. That is a single-process planning subtotal:
role isolation may duplicate CKKS contexts/tables and allocator
baselines. The next bound must include both roles, actual live tables
and copies, transfer and queue overlap, and host cache. There is no
resource credit yet for dropping the four diagnostic references.

Only checkpoint-backed encrypted attention can establish trained
coverage. Current inputs are weights; the probe has no trained tokens,
encrypted scores, KV state or token feedback.
