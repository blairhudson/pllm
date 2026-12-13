# BumbleBee blinded polynomial phase and exact carry

Generated CPU discriminator for the [resident QK projection return](../../paper/methods/bumblebee-resident-qk.md).
Run `python -m benchmarks.research.bumblebee_blinded_phase` and
`python -m pytest -q tests/test_bumblebee_blinded_phase.py`. The single
Python process sees both generated views. No HE backend, network, installed
garbling implementation, or checkpoint is needed.

## Arithmetic and discriminator

In \(R_Q=\mathbb Z_Q[X]/(X^N+1)\), independently draw uniform \(A,B,C_p\)
and give the client \(B,C_c=AB-C_p\) and the provider \(A,C_p\).
With the size-two coefficient-form ciphertext kept at the provider and
the key kept at the client, open \(d=c_1-A\) to the client and \(e=s-B\)
to the provider. Their respective shares are \(c_0+C_p+Ae\) and
\(C_c+ds\). Adding cancels the pad terms and gives \(c_0+c_1s\).

The test enumerates 6,561 joint two-round opening outcomes in
\(\mathbb Z_3[X]/(X^2+1)\), with 81 dealer assignments per outcome, for
different fixed secrets and input pairs. Fresh pads give exact joint
uniformity of these openings in the model; deliberate reuse repeats \(e\)
under a fixed key and exposes differences of \(c_1\) through \(d\).
Synthetic slots retire on success, explicit burn, or failed evaluation;
the harness has no authenticated binding, concurrent ownership, or
erasure guarantees. Recorded role views contain local inputs, local
material, both transcript directions and only the local phase share.
These checks do not establish simulation of the full views or of a
composed protocol. A dealer that observes both openings can undo both
pads; using an offline noncolluding dealer here is a candidate requiring
explicit review.

Pinned data geometry is \(N=4096\), \(q_0=68{,}719{,}230{,}977\),
\(q_1=68{,}719{,}403{,}009\), \(Q=q_0q_1=4{,}722{,}344{,}527{,}977{,}019{,}809{,}793\),
and \(t=1{,}073{,}692{,}673\). These are the source-derived values for
`CoeffModulus::Create(4096, [36,36,37])`; exclude the 37-bit special
prime \(137{,}438{,}822{,}401\) from the first data level. The experiment
checked all 4,096 phase coefficients against a separate signed
negacyclic coefficient formula and 5,442 pinned carry inputs against a
separate rational rounding oracle. The toy sweep exhausts 289 share
pairs; focused tests also cover even-modulus half ties and pinned
remainder sums \(Q-1,Q,Q+1\).

For canonical phase shares \(u,v\), divide
\(tu+\lfloor Q/2\rfloor\) and \(tv\) by \(Q\) locally. Their quotients add,
and the two remainders contribute exactly one correction iff their sum
is at least \(Q\). If \(u+v\ge Q\), this adds exactly \(t\) to the
unreduced rounded quotient compared with the canonical phase, so it
disappears after reduction. Each remainder uses two radix-\(2^{36}\)
limbs. The two 37-bit sums retain the low-limb carry and the 31-bit
quotient covers the entire output range \([0,2t]\), including the
remainder correction. The 73-bit remainder comparator has fixed
topology. The centered lift subtracts \(t\) or \(2t\) at the two
thresholds \(\lfloor t/2\rfloor+1\) and \(\lfloor t/2\rfloor+1+t\);
the resulting signed word is extended to 64 bits and masked. The
calculation assumes honest locally derived inputs in the three words.

## SEAL rounding caveat

Exact rational rounding is not total parity with the SEAL RNS kernel.
TenSEAL 0.3.17 source selects [SEAL 4.3.3 via CMake][cmake] and
[4.1.1 via Bazel][bazel]; qualify the installed artifact separately.
The inspected [4.3.3 RNSTool][rns] uses a 61-bit auxiliary prime
\(\gamma=2{,}305{,}843{,}009{,}213{,}489{,}153\). For scaled phase
\(z=\gamma t x\), fast conversion uses an unreduced CRT sum \(S\)
with \(S\equiv z\bmod Q\) and \(0\le S<2Q\).
The two intermediate residues represent \(k=(z-S)/Q\); centering the
\(\gamma\) residue and removing it yields rounding \(k/\gamma\).
Hence \(k=\lfloor z/Q\rfloor-\alpha\) with \(\alpha\in\{0,1\}\).
The upward half threshold can be delayed by up to \(3/(2\gamma)\) in
\(tx/Q\) units. At
`x = 1267804416154685797943`, the ideal residue is `288253495`
and the source-derived kernel model gives `288253494`. This is a
generated canonical phase witness; no backend executed.

## Conditional packed-block bound from source

For signed dot \(m\), use an integer lift \(x\) of the packed phase such
that \(|tx-Qm|\le E\). The sufficient condition
\(\gamma(Q-2E)>3Q\) leaves room for the RNS quotient correction in
addition to ideal rounding. Restrict the theorem to the following
source profile:

- Unmodified SEAL tag `v4.3.3`, commit
  `02a5c345a48281da2cdd382daec0ece02a3fae3f`. Use the BFV first-data
  level in the ordered chain \((q_0,q_1,P)\to(q_0,q_1)\), with \(P\)
  the special prime above. Use the 61-bit internal-prime selection and
  the `decrypt_scale_and_round` kernel above. The ciphertexts have
  size two, coefficient form, scale 1 and correction factor 1.
- `SEAL_USE_GAUSSIAN_NOISE=OFF`, standard deviation 3.2 with the
  [stock CBD sampler][sampler]: each side counts \(8+8+5\) bits, so
  \(|e_j|\le21\) coefficientwise. Generate the secret with the stock
  ternary sampler, and generate the public and Galois keys from that
  same secret and key context. Public encryption also samples ternary
  \(u\). Do not rely on independence, Hamming weight, a noise-budget
  sample, or the configured deviation alone for these bounds. Build
  options, patches, dependencies and bindings must preserve the
  listed sampling and exact modular arithmetic branches.
- Width 896, activation and reversed weight polynomial supported
  on indices \(0,\ldots,895\); each signed digit is in
  \([-127,127]\). This is the individual balanced radix-255 digit
  bound (`low = word - 255*high`, `high = (word+127)//255`), not a
  bound for the recombined word. Require at least two nonzero weights
  per row: [SEAL's generic lift][plainlift] subtracts \(t\) for negative
  coefficients modulo each \(q_i\); with fast lift active (\(q_i>t\)),
  the negative monomial shortcut instead uses \(t-|w|\), and the zero
  row can produce a forbidden transparent ciphertext. The pack's
  own shifts use positive unit monomials with ciphertext negation if
  needed, so they do not take the negative shortcut.
  \(2\cdot895<N\), so coefficient 895 of the product is the signed
  dot, without wrapped products. \(|m|\le896\cdot127^2=14{,}451{,}584<t/2\).

**Fresh phase and switch errors.** [Plaintext scaling][scaling] adds
\(\lfloor (Qa_{\mathrm{can}}+(t+1)/2)/t\rfloor\) to the fresh zero
encryption at \(Q\), where \(a_{\mathrm{can}}=a\bmod t\).
For a negative digit subtract \(Q\) from this lift; the result is
within 1 of \(Qa/t\). Symmetric zero encryption directly at \(Q\)
adds one CBD error, so the per-input phase error including scaling
is bounded by 22. The [coefficient-pair benchmark][pair] instead uses
public `Encryptor(context, public).encrypt`: [Encryptor][encryptor]
encrypts zero at the previous \(QP\) level and drops \(P\) first.
There the phase error is \(e_{\rm pk}u+e_0+e_1s\), of magnitude at most
\(21(2N+1)\) coefficientwise. [RNSTool][rnsdrop] subtracts the centered
\(P\)-residue of each of the two components and multiplies by \(P^{-1}\)
modulo \(Q\); combining those component roundings contributes at most
\((N+1)/2\) to the phase. Including scaling gives
\(21(2N+1)/P+(N+1)/2+1<2050\). The
[trained benchmark](../../examples/benchmarks/qwen_bumblebee_trained_key.py)
has a separate `encrypt_symmetric` call; neither case covers another
context or inferred encryption mode.

For each coefficient-form Galois switch, [KeyGenerator][keygen]
encrypts zero under the original secret at \(QP\) and adds
\(P s(X^g)\) only on the decomposition key's own data limb. The other
data limb and \(P\) carry only the encryption of zero. The
[switch implementation][switch] uses the two canonical coefficient
digits \(d_i\in[0,q_i-1]\), extending each to all limbs for NTT
convolution. Summing the key products gives the transformed \(c_1\)
secret term times \(P\), plus phase error \(\sum_i d_i e_i\).
Each output error coefficient is bounded by
\(21N(q_0+q_1-2)\). SEAL's BFV branch inverse-transforms the products,
subtracts each component's centered \(P\)-residue using
\((P-1)/2\), and divides by \(P\) modulo the data primes, then adds to
the existing ciphertext. The resulting phase error has a lift
bounded by
\[
 K\le \frac{21\cdot4096(q_0+q_1-2)}{P}+\frac{4097}{2}
   = \frac{24206929936912385}{274877644802}<88065.
\]
The component corrections cost at most \(1/2\) for \(c_0\) and
\(N/2\) after the negacyclic convolution of the \(c_1\) correction with
ternary \(s\). This bounds each switch even when its input contains
earlier errors.

**Address and error weights.** The [Rust owner][nativepack] extracts
\((b,a)\) at coefficient 895 with the negacyclic sign on the wrapped
entries and embeds it with that same phase at coefficient zero.
It multiplies both ciphertext polynomials by the inverse of 4096
modulo each data prime (12 modular halvings). This is exact RNS
pre-scaling of both signal and pre-pack error. The [Python owner][pack]
traces at \(h=b,2b,\ldots,2048\) for padded count \(b\), then pairs at
\(h=b/2,\ldots,1\). The generated owned cases fill \(b=128\) or \(256\)
exactly; no extra zero encryptions. They use respectively five traces
and seven pair levels, or four and eight, for 767 or 1,279 switches
over the whole block.

Backtrack from output address \(i\in[0,b)\). At a multiple \(k\) of
\(h\), \(g=1+N/h\) fixes the index modulo \(N\) with sign
\((-1)^{k/h}\); odd \(g\) is invertible modulo \(2N\), so no other
coefficient maps there. In `total + g(diff)`, even \(k/h\) doubles the
left input; odd \(k/h\) doubles the right input after undoing its
shift by \(h\). Each merge thus clears the current address bit,
selects the corresponding child, and introduces one switch error
at that output address. After backtracking through \(h=1,2,\ldots,b/2\)
the owner is \(i\) and the address is zero. Every preceding trace
retains zero, doubles its input there, and introduces one new switch
error. With initial weight 1, each reverse step charges the current
weight to its switch and doubles the weight moving to its child.
The twelve steps give input weight \(4096\) (canceling the exact
inverse) and switch weights \(1,2,\ldots,2048\) in powers of two,
summing to 4095. Hence pack addresses are \((0,i)\); no off-address
embedded coefficient or independent-error assumption enters their
bounds.

**Result.** Define \(C=22\) for symmetric-at-\(Q\), \(C=2050\) for
public-at-\(QP\)-then-drop. The public, uniform numerator ceiling is
\[
 E=t\,[4095\cdot88065+896\cdot127\,C].
\]
It is `389889589795728127` or `637665836913848575`, respectively. Both
are below \(0.000136Q\) and satisfy the strict gamma inequality with
exact integers. CPU controls backtrack every selected address in both
geometries and compare modeled 256-lane phase/carry cases for both
encryption paths, including signed maximal dots and a supported zero
dot. Regressions reject zero/singleton weight rows, out-of-range
digits, unsupported scale and a failed analytic margin; the canonical
near-half disagreement remains a separate control. Nothing here
inspects private weights or changes admitted behavior. Applying the
bound to other blocks would require proving their actual plane and
encryption premises without exposing rows. The linked generated result
below validates the two tested blocks. It does not imply total parity,
composed QK fit, security or admission.

## Resource estimates

56 packed products, 8,704 selected coefficients, two uint64 residues
per coefficient. All sizes here are arithmetic or source-based
estimates, not measured traffic, RSS, or allocator peaks.

| Item | Estimate |
| --- | ---: |
| One polynomial | 65,536 B |
| Dealer delivery, per role / total | 7,340,032 / 14,680,064 B |
| Online polynomial payload, per direction / total | 3,670,016 / 7,340,032 B |
| Carry online, provider→client / client→provider per slot | 5,196 / 261 B |
| Carry online total (replaces 15,937,024 B inner lifts) | 47,497,728 B |
| Proposed openings + carry online, excluding common traffic | 54,837,760 B |
| Garbling setup role keys, total | 316,416,512 B |
| Garbling setup with hypothetical metadata, total | 583,481,344 B |

The fixed clear topology counts 1,817 wires, including 601 AND gates,
across three words per role and one masked output. This is a compact
constructed topology, not a minimality proof. The
[`shared_circuit::Resources` formulas][resources] give 19,232 B
half-gates, 1,152 B constant labels, 30,683 B estimated public metadata
and 1,919,360 B builder allocation per slot. The proposal fits the
64K-wire/eight-word shape limits. The corresponding builder quote at
the wire ceiling is 26,387,456 B. Stream one circuit slot at a time;
four pads and both openings alone account for 393,216 B per packed
product across roles, before copies. The isolated parity run below does
not measure private setup, framing, translation, HE polynomial scratch,
or serialization and worker overlap in the composed path.
The 38,563,680 B baseline all-frame BFV quote includes common traffic
and is not a reply-only number to subtract wholesale. Reprice the
4,598,597,448 B pinned score launch floor with measured phase/carry
overlap, retained keys and pack buffers, context, monitoring and deadline
before any admission decision.

## Isolated generated packed SEAL parity gate

[`bumblebee_packed_parity.py`][gate] defines one width-896, 256-lane
block for each of `symmetric_q` and `public_qp_to_q`, with fresh keys
and pads per block. Execute only after independently reviewing these
separate build prerequisites:

1. **TenSEAL/SEAL:** use stock TenSEAL `v0.3.17` at
   `c394345018f780821701771523b04f735f6a8384`. Its [CMake path][cmake]
   fetches SEAL `v4.3.3` at `02a5c345a48281da2cdd382daec0ece02a3fae3f`.
   Use a clean CMake build, explicitly setting
   `-DSEAL_USE_GAUSSIAN_NOISE:BOOL=OFF -DSEAL_USE_INTEL_HEXL:BOOL=OFF
   -DBUILD_SHARED_LIBS:BOOL=OFF`. Build the two ordinary targets
   (`cmake --build <build-dir> --target _sealapi_cpp _tenseal_cpp -j 1`);
   both must link the **same** static `seal` archive. Audit their
   actual link inputs and the archive's compiler inputs/configuration
   for stock CBD (3.2), ternary sampling, and no overrides.
   Place both native modules at top level in the clean interpreter's
   import path, with the matching reviewed `tenseal` package wrapper.
   If the stock inverse-NTT API fails, qualify a copied-buffer probe
   against the same extension linkage before proposing a different
   selector.
2. **PLLM:** use the standard frozen release wheel workflow in
   [CONTRIBUTING.md](../../CONTRIBUTING.md#build-a-wheel): locked
   uv environment, disposable Cargo target, `uv run --no-sync maturin
   build --release --locked -j 1`, then ordinary wheel installation
   before cleanup. Review the frozen source commit, normal compiler
   inputs/output, wheel and installed package/extension file origins
   together. Run the experiment/test sources from the frozen checkout
   with an installed wheel in the selected interpreter's site
   directory, without an editable install or source-package overlay.

- The reviewed build record is a JSON object with `tenseal_commit`
  (`c394345018f780821701771523b04f735f6a8384`), `seal_commit`
  (`02a5c345a48281da2cdd382daec0ece02a3fae3f`), `seal_build`
  (`cmake-4.3.3-static`), `sampler` (`stock-cbd-3.2`), `pllm_build`
  (`uv-maturin`), a full `pllm_commit`, and `files`. Each `files` entry
  is `{"path": "<absolute canonical path>", "sha256": "<digest>"}`.
  Exact keys: `tenseal`, `sealapi` and `pllm_package` (Python package
  initializers), `tenseal_extension`, `sealapi_extension`, `pllm_native`,
  `packing` (installed `coefficient_repacking.py`), `projection` and
  `resource_runner` (frozen checkout coefficient-pair and resource
  wrapper sources), `seal_cmake_cache`, `seal_config` (generated `config.h`),
  `seal_archive` (actual static SEAL archive), `seal_link` (ordinary
  link evidence for both extensions), `pllm_build` (ordinary
  source/build evidence for installed `_native`).
- The reviewer must verify symbol/dependency resolution in the isolated
  interpreter and provide the external artifact pins and record SHA-256
  separately. The gate checks consistency with those pins; a caller
  supplying matching digests does not establish origin or linkage.
  Keep reviewed sources, interpreter and artifacts immutable through
  the run. Before importing packing, projection, or the native
  modules, the gate rejects preloaded packages, wrong origins,
  package-local SEAL extension fallbacks, missing evidence and mismatched
  digests. It also rejects configuration inconsistent with the reviewed build
  (`SEAL_USE_GAUSSIAN_NOISE`, `SEAL_USE_INTEL_HEXL`, `BUILD_SHARED_LIBS`
  all `OFF`). Dynamic SEAL and the [Bazel 4.1.1 dependency][bazel] are
  outside this selector; a TenSEAL package version, SEAL header, or
  matching output cannot substitute for build provenance.

With the reviewed fresh interpreter and resource admission, use an
offline, thread-limited, owned-process launch with a **600 s outer
deadline**, isolated writable scratch and ordinary JUnit. Supply a
fresh private `$SCRATCH` directory and the reviewed digest. Run in the
frozen checkout with a clean interpreter, no `PYTHONPATH`, and no
third-party pytest plugin autoload:

```sh
env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
PLLM_TEST_BUMBLEBEE_PACKED_PARITY=1 \
PLLM_BUMBLEBEE_PACKED_BUILD_RECORD=/reviewed/build.json \
PLLM_BUMBLEBEE_PACKED_BUILD_SHA256="$REVIEWED_SHA256" \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python -m pytest -q -o pythonpath= -o junit_family=legacy \
  --basetemp "$SCRATCH/pytest" --junitxml "$SCRATCH/generated-packed-parity.xml" \
  tests/test_bumblebee_packed_parity.py::test_live_generated_packed_parity
```

Startup checks the BFV scheme, degree, \(t\), ordered data/key moduli,
parameter IDs, previous key context, gamma and fast plaintext lift.
`is_valid_for` on the query, projected products and packed ciphertext
enforces BFV correction factor 1 alongside explicit first-data,
size-two, coefficient-form and scale-1 checks. Each generated Galois
key set must match all twelve requested elements and two decomposition
entries per element. The inverse NTT reads a **copy** of each
`SecretKey.data()` limb via `NTTTables(12, qi)` and reduces the result
modulo its prime (TenSEAL's named wrapper invokes the lazy kernel).
All three decoded limbs must agree on a ternary secret. If the reviewed
binding cannot expose or execute this API, refuse and identify a
same-linked test probe using the actual key-context NTT tables; a
separately linked replacement is not a fallback.

The [owned callback][pair] checks all addresses and 1,279 operations,
then reads and decrypts the **same** returned ciphertext inline before
the caller mutates it with a plaintext mask. For every lane it checks
the centered numerator residual against the analytic ceiling using
scalar negacyclic sums at both data primes and independent CRT, and
compares rational rounding, the signed scalar dot and SEAL's actual
plaintext residue (omitted trailing coefficients are zero). It then
uses one `SystemRandom` dealer slot, consumed before evaluation, to
compare both modeled share sums and masked clear carry outputs against
the independent results. A separate control checks the expected
linked-SEAL discrepancy outside the honest-block envelope. It never
receives the packed ciphertext or the packed-block key. It uses a
fresh disposable key in its own context and loads the crafted
ciphertext in memory if the reviewed binding exposes `load_bytes`.
Stock TenSEAL exposes a path-based loader: only the disposable
control frame (131,185 B) goes to an exclusive `0600` file under an
owner-only `0700` temporary directory. Require private scratch on the
isolated launcher and discard it after a hard kill before any retry;
normal return and exceptions remove the control directory before the
verdict. Unlinking does not imply secure media erasure. The packed-block
key and its copied coefficients are never serialized; ordinary pack
scratch still contains ciphertexts. Reports contain aggregate checks
only, with no keys, pads, phases or residuals. CPU tests cover generated
premises, origin/API refusals, scratch cleanup, and terminal veto.

The resource estimate charges a 32 MiB traced frontier, 4.5 MiB
Galois keys, 384 KiB for four pads and two openings, and separate query,
key/context, pool, serialization, CRT/NTT, clear-carry and interpreter
allowances. Its peak estimate with 25% margin is 530,677,760 B;
adding 2 GiB reserve gives a 2,678,161,408 B launch floor. The existing
priced policy keeps the 8 GiB aggregate
sampled RSS cap, 2 GiB ongoing reserve, normal pressure, zero growth of
swap used and Mach Swapouts, and 50 ms sampling through retirement
and report publication. The gate checks a 540 s work deadline with
30 s reserved for monitored retirement; cooperative checks and sampled
RSS do not replace the external deadline or supervise unowned work.
The report separates local query frame bytes, zero peer traffic and
composed traffic estimates (54,837,760 B estimated online payload,
excluding dealer/setup).

### Linked generated result (2026-12-12)

The isolated arm64 run used PLLM `ef314dbf` and the static SEAL 4.3.3 /
TenSEAL builds pinned above. Pytest reported **1 passed, 0 skipped** in
4.74 s. All 256 lanes in each mode matched the signed-dot and linked
SEAL results, including reconstruction from blinded phases and masked
clear carry. Each mode executed 1,279 automorphisms.

| Local measurement | Result |
| --- | ---: |
| Symmetric at Q | 1.655 s |
| Public at QP, then drop to Q | 1.578 s |
| Total test work | 4.155 s |
| Peak sampled aggregate RSS | 128,139,264 B (122.2 MiB) |
| Swap-used / swapout growth | 0 B / 0 B |
| Peer network traffic | 0 B |

The separate near-half control matched SEAL's `288253494`; ideal
rounding gave `288253495`, as expected outside the honest-block envelope.
The supervisor reported clean process retirement and empty temporary
scratch. This run establishes local generated parity. Protected
cross-process carry, trained-input admission, and end-to-end Qwen
parity remain unverified.

## Signed generated return block

`benchmarks/research/bumblebee_authenticated_return.py` stages one full
256-lane block over a synchronous in-process link. A long-lived fixture
issuer atomically burns both the batch and request/product/consumer
identities in its bounded process-local ledger before any delivery.
Pinned Ed25519 identities sign exact hello, channel-confirmation, opening,
carry and DONE bytes. The signed scope also binds ordered addresses,
numeric profile, mode, key epochs, request, destination and consumer.
The receiving side verifies the signature before decoding the shared
session frame and then checks its exact operation and phase.

The native adapter owns one lane of material at a time. Its slot accepts
no caller-supplied material object. The fixture verifies role-specific
delivery and proof of possession, consumes the slot once, and retains
both native outputs until the local gate. The provider completes first
on the final lane. If client evaluation fails, the gate withholds both
blocks. There are no background tasks: both synchronous roles must finish
all lanes and both signed DONEs must verify before one joint return.
Issuer, link, native adapter and release gate are trusted in-process;
this is neither distributed atomic commit nor independent key custody.

Bytes per generated block, using the modeled native frame lengths:

| Component | Bytes |
| --- | ---: |
| Opening payload | 131,072 |
| Carry payload (modeled) | 1,396,992 |
| Opening/carry framing and signatures | 209,396 |
| Signed hello / confirmation / DONE | 834 / 468 / 676 |
| Private pad delivery payload | 262,144 |
| Signed delivery statements and claim proofs | 138,188 |

Model-backed checks measure the signed Python envelopes and cover both
mode labels, a changed opening byte, role/phase/operation/channel faults,
substituted material identity, replay, expiry, incomplete issuance,
duplicate claims and failure before joint release.

An installed wheel built from `94d45ad2` with Rust 1.85.1 passed both
generated native cases (2 passed, 0 skipped, 23 deselected):

```sh
PLLM_RUN_GENERATED_BUMBLEBEE_NATIVE=1 python -m pytest -o pythonpath= -q \
  tests/test_bumblebee_authenticated_return.py -k native_generated_authenticated_block
```

The negative case reached native decoding on the last client lane after
provider completion. It refused the invalid label, consumed admission,
and released neither share. Tests took 2.48 s; the wheel build took
161.76 s. Swap stayed flat and the process group retired before cleanup.

Further work needs independently reviewed peer transport and private
material serialization, independent issuer custody, and ordered radix
join with exact floor25. No WAN, HE or trained evidence comes from this
slice.

## Generated role-local CRT/divmod handoff

`benchmarks/research/bumblebee_private_return.py` builds carry input from
each role's own first-data RNS limbs after `D = c1 − a` and `E = s − b`.
Each role computes its own polynomial contribution, performs canonical
CRT in `q0, q1` order, and submits `[lo36, hi36, quotient]` in the pinned
`(0, 0)` through `(0, 255)` packed address order. Only the provider adds
`floor(Q/2)` before divmod. A test-only dealer issues the independent pads
and product shares. Role state retires on finish, refusal or abort.

Generated tests cover 256 lanes under each mode identifier, including both
signed dot extrema, centered edges, wrap, and the ideal near-half
control. The mock carry returns ring-64 shares; tests run the independent
signed-convolution/CRT/rounding oracle after both roles finish. Header
faults cover plan, mode, BFV profile, key epoch, request, address/order,
role, stage, shape and noncanonical limbs. A second-role failure vetoes
joint publication even after the first role has finished its local work.
Three exact generated word pairs also pin the Rust handoff regression.
The synthetic mode labels do not establish BFV mode parity; the linked
BFV result above remains a separate single-process test.

`python -m pytest -q tests/test_bumblebee_private_return.py` passed **20**.
Together with `tests/test_bumblebee_blinded_phase.py` and
`tests/test_bumblebee_packed_parity.py`, excluding
`live_generated_packed_parity`, the suite passed **53**, with **1 deselected**.

One generated native handoff test passed at `70f86bf7` on Rust 1.85.1:

```sh
RUST_MIN_STACK=8388608 CARGO_TARGET_DIR="$build_dir" \
  cargo test --locked -j 1 -p pllm-garble --lib \
  shared_coefficient_carry::tests::generated_role_local_crt_divmod_handoff \
  -- --exact --test-threads=1
```

The test took 0.07 s (47.97 s with compilation), swap stayed flat, and
owned processes retired before cleanup.

Next seam: bind these role-local words and selected addresses to native
carry material and live peer frames. This requires independent issuer
custody, an independently reviewed authenticated material codec and
transport, and dual completion before publication. The generated envelope
checks establish expected metadata equality only. Ordered radix join and
exact floor25 still need private composition.

## Generated native carry slice

[`shared_coefficient_carry`][nativecarry] starts at the three post-divmod
words for one coefficient. Physical client (sharing role 0, Yao receiver
1) submits the unshifted divmod and gets the centered result minus a fresh
ring-64 mask. Physical provider (sharing role 1, Yao sender 0) submits the
divmod with the public `floor(Q/2)` numerator offset and gets the mask.
The carry, reconstructed phase and unmasked result have no role-local
output path.
The component checks local word widths, canonical remainder and role
quotient range. It assumes honest, correctly bound local CRT/divmod;
range checks do not prove provenance or coverage of the rounding margin.

Exact counts derived from the native topology and the existing
[`Resources`][resources] formulas, per coefficient:

| Field | Bytes or count |
| --- | ---: |
| Input / total wires (cap 65,536) | 210 / 1,960 |
| AND / XOR / NOT / constant wires | 670 / 738 / 266 / 76 |
| `key_bytes` [provider, client] | [10,088, 28,537] B |
| `phase_bytes` [provider, client], by phase | [[78, 183], [5,118, 78]] B |
| Total online frame bytes | 5,457 B |
| `ciphertext_bytes` (half gates) | 21,440 B |
| `constant_bytes` | 1,216 B |
| `public_metadata_bytes` (encoding estimate) | 32,498 B |
| `allocation_bytes` (working-storage formula) | 1,974,272 B |

Generated clear and mock checks: **33 passed, 1 deselected** with
`python -m pytest -q tests/test_bumblebee_blinded_phase.py
tests/test_bumblebee_packed_parity.py -k 'not live_generated_packed_parity'`.
A separate integer spot check matched 23 fixture cases against the clear
model. These checks do not execute native labels or transport. Native
regressions assert the counts and stage local words and opaque frames, then
reassemble output in a test oracle after both roles finish. They cover
signed extrema, low-limb carry, `Q-1/Q/Q+1`, the 73rd sum bit, both
center/wrap boundaries, the covered positive control and the ideal
near-half output `288253495`. They also cover wrong role/context/shape,
stale issuance, cancellation and one-use checks.

An isolated run at `4ee91d18` with Rust 1.85.1 passed all seven generated
native regressions:

```sh
RUST_MIN_STACK=8388608 CARGO_TARGET_DIR="$build_dir" \
  cargo test --locked -p pllm-garble --lib -j 1 shared_coefficient_carry \
  -- --test-threads=1
```

Cargo took 47.52 s including compilation; tests took 0.87 s. Swap used
stayed flat, and build/test processes retired before the disposable Cargo
directory was cleaned. This qualifies generated native carry labels with
in-process role material.

Bind selected coefficient order and BFV context to authenticated peer
frames and issuer material before staging the carry. Current role
material is a move-only in-memory handoff; no
authenticated material codec, independent issuer custody, cross-process
transport or cross-issuance inventory guarantee is established. The
second-phase receiver header does not attest successful evaluation;
bilateral completion and publication belong to the enclosing protocol.
Before a trained run, the private return must compose with the ordered radix join
and exact floor25, and trained inputs must pass a reviewed range and
rounding-margin admission.

### One-lane packet codec

The generated schedule pins the public binding in both role headers across
fresh issuances. The codec reconstructs ordered wire and gate indices locally,
without generating labels or using the schedule digest as a constructor. The
provider packet holds ordered input encodings, OT sender pads and the mask.
The client packet holds evaluator material, output commitments, and OT choices
and selected pads. It contains no topology, free-XOR delta or input-label pairs.

The local round trip uses immutable, move-only issuer custody to bind exact
bytes to the expected recipient, role, context and issuance. Packet length and
public schedule are checked on restore. Allocation leases survive failed
restore until the owned secret bytes are erased. A checksum alone does not
authenticate delivery or grant one-use admission.

Linked validation at `bf4bc95a` passed all 18 generated Rust checks: 6 role
packet, 9 carry, 2 schedule and 1 erase-before-refund. Each selector ran
separately with `RUST_MIN_STACK=8388608`, disposable `CARGO_TARGET_DIR`, and
`cargo +1.85.1 test --locked -p pllm-garble --lib -j 1 <selector> --
--test-threads=1`. The selectors, respectively, were
`shared_circuit::generated_role_packet::tests::`,
`shared_coefficient_carry::tests::`, `boolean::shared_codec::schedule::tests::`,
and `material_wire::tests::secret_storage_erases_before_lease_refund`. Every
invocation exited zero, swapouts stayed flat, and the test jobs retired.

Cross-process delivery still needs confidential authenticated exact bytes
bound to the recipient, operation and issuance, one claim per role after
authentication, and terminal burn. The signed Python fixture's expiry applies
to its in-process gate; its local monotonic deadline is not a wire timestamp.

[cmake]: https://github.com/OpenMined/TenSEAL/blob/v0.3.17/cmake/seal.cmake
[bazel]: https://github.com/OpenMined/TenSEAL/blob/v0.3.17/tenseal/deps.bzl
[rns]: https://github.com/microsoft/SEAL/blob/v4.3.3/native/src/seal/util/rns.cpp
[resources]: ../../crates/pllm-garble/src/shared_circuit.rs
[nativecarry]: ../../crates/pllm-garble/src/shared_coefficient_carry.rs
[gate]: ../../benchmarks/research/bumblebee_packed_parity.py
[pair]: ../../examples/benchmarks/qwen_bumblebee_coefficient_pair.py
[pack]: ../../python/pllm/runtime/coefficient_repacking.py
[nativepack]: ../../crates/pllm-core/src/coefficient_repacking.rs
[sampler]: https://github.com/microsoft/SEAL/blob/02a5c345a48281da2cdd382daec0ece02a3fae3f/native/src/seal/util/rlwe.cpp#L21-L101
[plainlift]: https://github.com/microsoft/SEAL/blob/02a5c345a48281da2cdd382daec0ece02a3fae3f/native/src/seal/evaluator.cpp#L2014-L2121
[scaling]: https://github.com/microsoft/SEAL/blob/02a5c345a48281da2cdd382daec0ece02a3fae3f/native/src/seal/util/scalingvariant.cpp#L69-L113
[encryptor]: https://github.com/microsoft/SEAL/blob/02a5c345a48281da2cdd382daec0ece02a3fae3f/native/src/seal/encryptor.cpp#L122-L214
[rnsdrop]: https://github.com/microsoft/SEAL/blob/02a5c345a48281da2cdd382daec0ece02a3fae3f/native/src/seal/util/rns.cpp#L789-L827
[keygen]: https://github.com/microsoft/SEAL/blob/02a5c345a48281da2cdd382daec0ece02a3fae3f/native/src/seal/keygenerator.cpp#L301-L333
[switch]: https://github.com/microsoft/SEAL/blob/02a5c345a48281da2cdd382daec0ece02a3fae3f/native/src/seal/evaluator.cpp#L2575-L2817
