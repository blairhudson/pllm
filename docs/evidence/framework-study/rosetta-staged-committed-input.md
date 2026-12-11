# ROSETTA staged committed-input preflight

**No fit through installed contracts.** A staged literal design has room under
the reference wire cap before authentication costs. No audited candidate
provides the committed role input **and** the authenticated inter-stage link.

| Reusable piece | Scope and missing contract |
| --- | --- |
| `crates/pllm-garble/src/shared_circuit.rs` | The builder allocates role-separated input wires and hands active labels to the evaluator via local-dealer random OT, but `issue_widths` only passes ring sums to its closure. The public shape caps both input and output counts at eight words of up to 64 bits; an 828-bit hash-state handoff also exceeds that interface. Output decoder hashes validate labels of this circuit, then release the evaluator's masked values. Neither those values nor the garbler's independent masks are authenticated as inputs to the next issuance. |
| `shared_centered_lift.rs` | Move-only local material; binds request, dealer, ordered peers, role and expiry with numerical context, and failed import burns the slot. No serialization, owner-attestation equality, stage-to-stage transfer, or globally unique slot admission. |
| `python/pllm/runtime/shared_session.py` | Requires externally authenticated peer fingerprints, checks bilateral commitment and derives a nonce-bound channel; frames enforce sender and sequence. Authenticates which peer delivered bytes. It cannot attest that peer's OT choice or locally supplied share came from a prior circuit. |
| `benchmarks/research/rosetta_split_owner_ingress.py` | Pinned Ed25519 role and key-epoch attestation plus issuance-wide one-use admission. Verifies signed SHA-256 digests, not the role's private circuit inputs. |
| `python/pllm/runtime/authenticated_mpc.py` | MAC-checked opening in an arithmetic simulator that holds both shares. No distributed committed-input bridge to the current garbling reference. No already-reviewed compatible committed-input primitive was found. |

## Conditional price

Run `.venv/bin/python -B -m benchmarks.research.rosetta_staged_ingress_cost`.
Fold the first public SHA-256 block per role. Four 16-round circuits process
the remaining block per role, carrying 256 chaining-state bits, the 512-bit
rolling schedule and the original 60-bit phase. The fourth checks the
256-bit digest and canonical range, and forwards the **same** 60 phase bits
with a private validity bit. No stage exposes SHA state, blind, phase or a
per-owner verdict. The final arithmetic stage would take the two linked
verified phases, form the 61-bit sum, reduce mod `M`, round exactly to Q25,
and combine with the separately admitted body contributions under joint
validity. There is no second caller-supplied copy of either phase.

| Stage | Boolean wires |
| --- | ---: |
| SHA-256 stages 1–4, each role | 25,638 / 37,582 / 37,582 / 38,056 |
| Final conversion and body gating | 54,667 |
| Peak / current wire cap | 54,667 / 65,536 |
| Aggregate wires / AND gates | 332,383 / 106,147 |

Model assumes separate role-private input labels and a fresh XOR mask per
outgoing bit. Aggregate evaluator AND tables and constant labels: **3,499,568
bytes**, included in **4,441,339 bytes** of logical dealer payload. Current
inner label/OT frame pricing extended to these unequal input widths:
**268,927 bytes** across 36 modeled frames. These counts exclude link
authentication/proofs, dealer and outer session codecs, public topology
metadata, admission, sampler and ciphertext publication. The computation
tariff is not an end-to-end wire or resource quote.

## Required link

The generated one-bit fixture distinguishes a masked handoff from a consistent
one: holding the predecessor fixed, both canonical XOR-share values can be
encoded for the next circuit; only one preserves the predecessor bit. This
is an algebraic discriminator, not a transport or garbling test.

A viable handoff must prove/select only the successor label for the same
predecessor bit (or authenticate both shares and verify them **inside** the
successor). Bind position, ordered role, predecessor and successor circuit
issuances, signed commitment pair, channel, request, lane, material ID and
source/target key epochs to the link and its dealer admission. Keep blinds,
phase and intermediate state hidden from the other role. The final gate must
consume those exact linked wires and bind target key, `A`, both body
contributions and the final jointly valid ciphertext in one publication
barrier. Public hashes of the context, separately validated local values, or
an acknowledged frame cannot replace any of these equalities.

Reserve the full cohort from local admission before private work; wire claims
must not select unrelated inventory. Allow one import per stage and role.
Abort an in-flight cohort and retire its remaining material on replay, wrong
recipient/epoch, cross-stage substitution, malformed labels, timeout,
cancellation or invalid equality; refuse terminal replay without changing
published state. No partial validity or body publication and no retry
against existing material. Current transport and local import primitives do
not jointly enforce that whole-cohort state machine. The source-phase and
target-key provenance proofs remain separate from commitment continuity.

No denominator was reconstructed and no encrypted error was measured.
Analytic allowance remains `190 − 0.5 − 6.272 = 183.228` Q25 codes after
quantization and the conditional bottom-M bound.
