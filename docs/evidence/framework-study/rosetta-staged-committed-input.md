# ROSETTA staged committed-input preflight

**No fit through installed contracts.** A staged literal design has room under
the reference wire cap before authentication costs. A generated label-only
edge works with a trusted test dealer; no installed primitive combines that
edge with committed role inputs and protected publication.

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
align by `−16,370` (`23,410 → 7,040`), and combine with the separately
admitted body contributions under joint validity. There is no second
caller-supplied copy of either phase.

The existing 86-bit add includes alignment without increasing gate count.
Write `Q = Q25`, `a = ALIGNMENT mod Q`, and `p = (p0 + p1) mod M`.
Canonical inputs sum to at most `2M−2`, so one conditional subtraction
gives `0 ≤ p < M`. Odd `M` precludes ties, and the frozen round formula
equals `floor((Qp + floor(M/2))/M) mod Q`. Use the constant
`floor(M/2) + M·a`: division shifts the quotient by exactly `a` and the low
25 bits implement the signed alignment modulo `Q`. The constant is less
than `MQ`, so the numerator is nonnegative and less than `2MQ < 2^86`.
During restoring division the shifted remainder stays below `2M < 2^61`.
The two separately supplied body words may each range over `[0,Q)`; their
two 25-bit additions preserve the same modulo result for the whole range.
Generated vectors compare the fixed-width model against the frozen seal
and an independent centered rational oracle, including negative centered
phases, the alignment wrap, and the cyclic rounding edge.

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

## Generated label-only edge and remaining contract

The cost probe's algebraic control shows that a plain XOR handoff does not
enforce continuity. `benchmarks/research/rosetta_label_link.py` instead
models a single label-only edge using two independent circuit deltas and
issuances. A trusted test dealer sees both encoding sets at setup and seals
each semantic predecessor label's matching successor label in a row keyed
by that predecessor label. The low label bit selects a row, not a semantic
bit. Dealer signs the full capsule under the exact admitted link context.
Evaluator receives one active predecessor label and a 152-byte public
capsule, gets only the corresponding active successor label, and has no
intermediate decoder, input pair, or OT. Tests exercise both semantic
branches, wrong label, swapped/tampered rows, wrong role/cohort/positions/
epochs, and refusal after failure or success. The tests pass a locally
authenticated evaluator identity as fixture data; no transport is
implemented. Capsule bytes are separate from the XOR baseline tariff.

This assumes **new deployment setup trust**: a dealer authorized for both
encodings, pinned credential, and a path that releases exactly one
predecessor label and accepts only its translated successor input. A dealer
retaining the encoding sets can decode any active label it later sees.
The experiment has no actual predecessor/successor garbling execution,
remote setup, cross-edge atomicity, malicious-security proof or erasure
claim. Only the single-edge admission burns in the fixture.

Evaluator identity must be canonical 32-byte `bytes`; equal-valued
mutable aliases are refused. If ledger admission fails, translation never
starts and no active successor label is published. A ledger error does
not confirm a burn.

### Staged real-label unit test (source design only)

Proposed sole shared source change: a generated test inside the existing
`#[cfg(test)] mod tests` in `crates/pllm-garble/src/boolean.rs`. It needs
that module's private access to wire encodings and active output labels;
`shared_circuit.rs`, the public Boolean API, the Cargo manifest, and
deployment wiring need no change. The file is clean at the audit snapshot;
repository history shows `f15bd437` (Blair Hudson) as its latest change and
does not name a delegated owner. Shared-file write ownership still needs
coordinator assignment; no Rust source was edited or executed.

1. Build two fresh `BooleanCircuitBuilder`s: `x AND y` and a unary `NOT`.
   After `finish`, while both `BooleanCircuitClient`s are dealer-local,
   pair the actual predecessor output encoding and actual successor input
   encoding by semantic bit. Check distinct issuance IDs and deltas. Seal
   a two-row fixture capsule under the active labels. For the minimum
   Rust-only test, use separately domain-separated SHA-256 mask/tag rows
   and a dealer-pinned capsule digest in local admission, with no new
   dependencies. This tests real-label custody and continuity, not parity
   with the Python fixture's AES-GCM/Ed25519 codec.
2. Transfer only active `x,y` input labels and the predecessor program to
   the evaluator. Drop the predecessor client without making a decoder;
   retain the successor's **final** decoder only and drop its input pairs
   before evaluation. Use `BooleanCircuitProgram::evaluate` to produce one
   opaque predecessor output. A test-private consuming relay checks its
   issuance and shape, admits the locally selected one-use cohort, validates
   the capsule and opens exactly one row. Bind both exact circuit IDs,
   output and input positions, ordered owner role, authenticated evaluator
   and channel, request/lane, signed commitment pair, cohort and both key
   epochs. Move the translated label into the successor's sole input slot
   with the successor issuance ID. No alternate input, decoder or OT at
   the edge. Decode only the final successor output.
3. Use fresh material for all four truth-table entries and compare the
   final bit with `!(x && y)`. Refuse after a row swap, tamper, unrelated
   predecessor active label/issuance, wrong successor issuance, position,
   role, channel, commitment pair, cohort or key epoch. A second use of
   successful or faulted admission must fail; admission failure must return
   no label and make no burn claim. Check the final result stays unpublished
   on every refusal. A test-local authenticated context is a fixture,
   retaining the existing trusted-dealer and one-active-label assumptions.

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
