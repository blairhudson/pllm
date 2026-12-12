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

For an honest unwrapped expected integer code \(m\), a sufficient
condition is a public analytic bound \(E\) on \(|tx-Qm|\), with
\(\gamma(Q-2E)>3Q\). The bound must cover actual encryption scaling and
noise, plaintext multiplication, coefficient extraction/packing,
automorphisms and key-switch error, and all intermediate moduli. A
positive observed noise budget or a successful sampled phase alone
cannot establish this margin. The current clear model therefore
qualifies ideal rounding only; arbitrary canonical input parity would
require modeling actual kernel rounding inside the shared reduction
or an independently justified admissible domain.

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

1. Bind the exact installed TenSEAL/SEAL/native artifacts, first-data
   parameter ID, data primes in order, special prime, BFV coefficient
   form, size two, and Galois keys. Generate one 256-lane projection
   block with the existing
   [owned coefficient pack schedule](../../examples/benchmarks/qwen_bumblebee_coefficient_pair.py);
   generate inputs and signed weights locally and compute each packed
   dot by independent scalar arithmetic. Capture the packed object
   before the current plaintext mask, using a test-only seam. Reject
   unexpected level, layout, size, or coefficient indices.
2. In a generated-only isolated oracle arm, compute the raw
   \(c_0+c_1s\) coefficient residues independently per data limb
   (bringing the secret into coefficient form if needed), reconstruct
   each phase by CRT, and obtain SEAL's decrypt of the same packed
   ciphertext. In the separated candidate arm use fresh pads, compare
   all selected phase-share sums in the isolated oracle, and compare the
   exact carry result to rational rounding, SEAL plaintext residues, and
   the direct centered dots. Derive and check the sufficient honest
   packed-error margin above for all selected addresses. Keep evaluated
   ciphertext, key, raw phase and noise diagnostics out of peer frames.
   In the isolated oracle separately try the crafted near-half phase
   as a source-model check, without treating it as an honest pack.
3. Reject any mismatch, unsupported shape, exhausted material, or
   missing analytic margin. Record actual selected counts, setup and
   online bytes, timing, and resource/retirement outcomes; keep the
   existing caps and run under the monitored generated policy. A pass
   would establish generated honest-block parity only.

[cmake]: https://github.com/OpenMined/TenSEAL/blob/v0.3.17/cmake/seal.cmake
[bazel]: https://github.com/OpenMined/TenSEAL/blob/v0.3.17/tenseal/deps.bzl
[rns]: https://github.com/microsoft/SEAL/blob/v4.3.3/native/src/seal/util/rns.cpp
[resources]: ../../crates/pllm-garble/src/shared_circuit.rs
