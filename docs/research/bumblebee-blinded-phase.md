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
encryption premises without exposing rows. This is a source theorem
and generated arithmetic check; linked-source verification and
native observations are still open. It does not imply total parity,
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
product across roles, before copies. No private setup codec, framing,
translation or HE polynomial scratch accounting, serialization overlap,
allocator/worker measurements, or runtime timings exist for this path.
The 38,563,680 B baseline all-frame BFV quote includes common traffic
and is not a reply-only number to subtract wholesale. Reprice the
4,598,597,448 B pinned score launch floor with measured phase/carry
overlap, retained keys and pack buffers, context, monitoring and deadline
before any admission decision.

## Next gate: one real generated packed SEAL block (unrun)

This is an implementation recipe for an explicitly opt-in isolated
test, not an existing native selector. One block per selected encryption
path; a public-path pass cannot certify symmetric encryption or vice versa.

1. Before HE execution, bind the imported TenSEAL `sealapi` extension,
   the actual SEAL code linked into or loaded by it, and the imported
   PLLM `_native` artifact by resolved path and digest. Require
   corresponding source/link provenance and generated build configuration
   establishing the stock SEAL commit, CBD selection, sampler constants,
   prime selection, BFV kernel and packing source above. A wheel version,
   serialization header, dependency version declaration, or matching
   samples do not establish linked-source verification; refuse if the
   build cannot be bound. Bind actual scheme, degree, \(t\), ordered data
   and key moduli and parameter IDs, `prev_context_data` (the key level
   for the public case), first-data size/form/scale/correction factor,
   and Galois key IDs and elements from `geometry(4096, 256)`. A test-only
   linked probe may be needed where the binding cannot expose a premise.
2. Use `generated_packed_fixture(256)` and `check_packed_fixture` before
   encrypting; run the premise rejections separately. Reuse [coefficient
   pair][pair] `_context`, `_polynomial`, and `save_frame`; generate keys
   locally and explicitly choose public `encrypt` for the pair path
   or secret-key `encrypt_symmetric` for the symmetric-at-\(Q\) path.
   Call `_project_and_mask(..., pack_owned=capture)` with a test-local
   wrapper that delegates its exact args to `packing.pack_lwes_owned`.
   In that callback, immediately snapshot the returned packed object
   **before** returning it to the caller (which mutates it in place),
   and check all returned addresses and the 1,279 operations. Use
   bounded serialization and reload the snapshot into a separate
   object, or finish diagnostics inline before returning. Ignore the
   downstream masked result. No production hook or routing edit needed.
3. In the isolated test, independently read both packed ciphertext
   components at both data primes. Obtain the coefficient-form secret
   by inverse NTT of the key-level limbs in an isolated test-only reader
   (e.g. same-linked SEAL probe using the context NTT tables on a copied
   secret buffer). Check all signed coefficients are ternary and
   consistent across limbs. For every \(i=0,\ldots,255\), use the scalar
   negacyclic coefficient sum on each limb, independently CRT-compose
   with the two primes, and set \(r_i\) to the centered residue of
   \(t\,\mathrm{CRT}(c_0+c_1s)_i-Qm_i\) modulo \(tQ\), for scalar signed
   dot \(m_i=\sum_j a_jw_{ij}\). Require \(|r_i|\le E\) and the strict
   analytic margin independently of the observed errors.
4. For this same packed object, CRT-compose `c0` and `c1` for the
   blinded-phase fixture. Draw independent fresh uniform \(A,B,C_p\)
   with an OS-backed RNG for the block, issue one slot, and burn it on
   first evaluation or failure. For **all 256** selected addresses,
   require the modeled role-share sum to equal the independent CRT
   phase, and the reconstructed centered carry to equal direct rational
   rounding and the exact signed dot. Compare its residue modulo \(t\)
   against the same object's actual SEAL decryption (missing trailing
   coefficients are zero).
   The canonical near-half source mismatch is a separate control,
   outside the honest-pack envelope. Reject missing premises, failed
   margin, reused material or any lane mismatch before publishing.
   Keep raw ciphertext, secret, pads, phase and per-lane residuals
   inside the isolated test; no peer frames are required for this gate.
5. Quote the 256-lane traced frontier (32 MiB raw ciphertext words),
   twelve two-entry Galois keys (4.5 MiB raw), query, public key if
   needed, retained key/NTT contexts, pair/trace workspace, bounded
   pack/serialization and CRT/Python object overlap, and four pad plus
   two opening polynomials (384 KiB raw). Charge the actual additional
   snapshots, conversion scratch and carry strategy; these payload
   floors are not RSS or a launch quote. Use the existing monitored
   generated policy with unchanged caps, deadline, offline execution,
   owned scratch and cleanup through verdict publication. Measure
   aggregate RSS/headroom, pressure and swap, timing and retirement;
   report observed local serialization/payload bytes separately from
   modeled dealer, opening and carry traffic (zero peer network bytes
   for this isolated fixture). This gate uses no checkpoint and
   establishes generated pre-mask block parity only.

[cmake]: https://github.com/OpenMined/TenSEAL/blob/v0.3.17/cmake/seal.cmake
[bazel]: https://github.com/OpenMined/TenSEAL/blob/v0.3.17/tenseal/deps.bzl
[rns]: https://github.com/microsoft/SEAL/blob/v4.3.3/native/src/seal/util/rns.cpp
[resources]: ../../crates/pllm-garble/src/shared_circuit.rs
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
