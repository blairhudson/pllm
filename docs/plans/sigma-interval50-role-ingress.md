# Paired Interval50: role-local ingress and evaluation

## Implemented boundary

`retained::AcceptedPair::issue_interval` consumes the managed dealer position
after both staged receipts. `EvaluatorRequest::stage_interval` imports one
fresh evaluator bundle using its own staged predecessor and independently
pinned `IntervalPosition`. The predecessor commitment includes the admitted
unsigned Q24 geometry and request identity; the successor binds a fresh
issuance and ordered exponent/multiplier wires. Ingress reserves each owner's
incremental capacity before any successor material factory or read. The
retained dealer masks and evaluator floor tiles stay in their original owners.

The fixed 1040-byte record is an existing `material_wire` envelope around the
744-byte GPU50 key and two 88-byte correction/Select records, exponent first.
Each child is two correction words, the Select nonce and five Select words.
`EvaluatorRequest::run_interval` stages and evaluates over the same owned,
authenticated peer endpoint and original deadline. Each role consumes its own
staged masked word and GPU50 key in one scan, feeding both native correction
children in order. The binding, role, budget and exact local predecessor floor
owner must match before the scan. The two evaluator-only exchanges each carry
both ordered native frames. A final peer-only confirmation binds the sender,
paired position and both masked outputs. Local failures erase provisional work
and close the endpoint; a peer that fails its multiplier child cannot confirm.
Neither scalar, native frame, output nor confirmation goes to the dealer.

After peer confirmation, roles use distinct Interval50 Ready, Permit, and
Staged records on the original dealer links under the original deadline.
Records identify only the public pair digest and sender/recipient role. The
dealer burns its pending position before reading control and creates one
opaque `AcceptedInterval` only after both bound staged receipts. The owner
holds dealer masks and both role links; each role keeps its floors and paired
outputs private and its peer endpoint live through bounded retirement.

There is no cross-process accepted-output handoff. A local permit or receipt
cannot tell a role that the dealer obtained both receipts, and separate
notifications on these links can reach only one role. A downstream region
needs its own bilateral acceptance boundary before consuming these outputs.
The test-only terminal signal is sent after dealer acceptance to check the
oracle; it is not a successor protocol.

The first transport boundary ends at the two **masked** Interval50 outputs:
exponent in ring13 and normalization multiplier `u` in ring50. It does not
evaluate the width-dependent inverse table, apply RMSNorm, or extend the D43
approval.

## Existing owners

- `public_projection/residual_floor/row_energy.rs`: the width-896 synthetic
  producer adds one Q24 **code** after summing squared Q12 floor codes. Admission
  bounds each floor by `2^19` in magnitude, so the unsigned scalar satisfies
  `1 <= S <= 1 + 896 * 2^38 < 2^50`. Each evaluator computes a common masked
  scalar; `EnergyRelease` owns the dealer mask and currently only exposes
  a consuming diagnostic decode. The two-child probe sends the masked scalar
  to the dealer after the bilateral row ACK. Neither that decode nor a raw
  diagnostic frame is a continuation capability.
- `source_lookup/interval50.rs`: one GPU50 key pair feeds two independent
  correction/Select children in fixed exponent-then-`u` order. `MasksFor`
  owns both output masks; each `PartyFor` owns just its GPU key, its two
  correction/Select states and scan/control leases. The pair uses one scan
  per evaluator. Frames and outputs retain the original declaration via
  `Arc`; the ingress checks `EnergyBinding`, role, and pointer equality with
  the original D43 source. This identity is local, as is the budget identity
  checked at issuance.
- D43's `typed/layernorm4/parent` mints the energy loans from a fixed
  producer and ordered use ledger. Its runtime coordination has both
  evaluator slots, and its continuation retains dealer material. Neither
  the keeper nor the coordination object is a role-local export.
- `compact_dpf/gpu127.rs` has a canonical 744-byte role-specific GPU50 key
  codec. It validates profile and role but carries no row, source, issuance,
  or correction/Select identity. `material_wire` already supplies a bounded
  role/binding/nonce/body envelope, exact reads and checked fixed-word decode.
  Its SHA-256 is a framing checksum; caller-owned authenticated admission
  supplies provenance and replay protection. `elementwise_product/channel.rs`
  is a precedent for reading under reservation, not an Interval50 codec.
  `CorrectionFor` and reconstructed `selection::PartyFor` have no fresh
  material codec. Exporting the GPU key alone cannot execute the pair.

## Wire contract through paired acceptance

1. **Bind before issuance.** A consuming handoff from the original row-energy
   mask owner authorizes one Interval50 position. A separate consuming handoff
   from each evaluator's own completed row-energy output supplies its single
   canonical masked word after bilateral completion. Pin plan, session,
   operation, row/tensor position, predecessor wire and issuance, consumer
   use, source/numeric profile (unsigned ring50/Q24, width, guard code and
   admitted bound), both ordered output wires, and fresh paired issuance.
   Each recipient must have these expectations from authenticated session
   state, independently of fields in received bytes. An equal digest or
   duly formatted scalar cannot manufacture producer authority. Keep the
   input mask with the dealer; do not call `EnergyRelease::decode`.
2. **Move one fresh evaluator bundle per role.** Under one outer
   `material_wire` envelope, the fixed body is one existing GPU50 key
   followed by ring13 correction/Select and ring50 correction/Select. Each
   child carries its existing 32-byte Select issuance nonce, two role-local
   correction words (arithmetic and XOR predicate mask contributions) and
   five role-local Select coefficients. The fresh correction share is zeroed
   scratch, computed later from the scan, and does not travel. Fixed
   little-endian `u64` records give a 920-byte body and a 1040-byte packet
   before transport framing. Each predicate contribution must be a bit;
   all other words must be canonical in the child's ring. Derive the
   correction binding from the admitted output context, table identity and
   paired nonce. Retain the existing Select nonce at fresh issuance (only
   its binding survives today) so the receiver can derive the corresponding
   Select binding from that child's correction context. No phase, scan result,
   work buffer, dealer mask, dealer keeper, or opposite-role state travels.
   The new codec belongs at the native correction and Select owners; its
   import path reconstructs *fresh* state using those existing owners and
   transitions. Do not build an evaluator that accepts a caller-supplied
   exponent, multiplier, or coordinate.
3. **Reserve and retire the pair as one position.** Quote dealer issuance,
   simultaneous original/encoded backings, complete per-role decode and
   evaluator state, scan and Select work, transport staging, and retained
   sources/frames/outputs before material factories; each process enforces
   its own counter and the admission checks the combined bounded quote.
   Quote exact packet geometry independently of the packet; do not trust a
   sender's sizes or substitute wire bytes for resident bytes. After an
   authenticated attempt claims the expected position, burn it before body
   parsing. Validate both children before exposing a fresh evaluator. A
   malformed/missing child, cancellation, disconnect or replay retires
   the pair and dependent uses; no same-position retry or half-result.
    After evaluation, each role confirms the masked results over the peer link
    before sending Ready. Permit authorizes private staging only. Dealer
    acceptance requires both Staged records before the deadline. Failure closes
    both dealer links; role-local custody retires on failure, EOF, or deadline.
    Native exchange is two 96-byte correction frames then two 84-byte Select
    frames per role, followed by the 32-byte peer-only confirmation. Dealer
    control carries neither the native frames nor confirmation.
4. **Leave results owner-bound.** Both outputs remain attached to the
   admitted source and role until passed by move into an owning modular
   product/TR/coordinate continuation. The exponent and `u` alone do not
   compute RecSqrt, and D43's width-4 inverse table cannot serve width 896.

## Runnable conformance at the current boundary

```sh
out=$(mktemp -d target/sigma-interval50-oracle.XXXXXX)
.venv/bin/python -m examples.benchmarks.qwen_sigma_masked_projection \
  --row-energy-oracle --output "$out/report.json"
CARGO_TARGET_DIR="$out/cargo" RUST_MIN_STACK=8388608 \
  cargo +1.85.1 test --locked --offline -j 1 -p pllm-garble --lib \
  masked_wire_reference::typed::layernorm4::parent::interval_tests
CARGO_TARGET_DIR="$out/cargo" RUST_MIN_STACK=8388608 \
  cargo +1.85.1 test --locked --offline -j 1 -p pllm-garble --lib \
  masked_wire_reference::public_projection::residual_floor::row_energy::retained::tests::process
```

The clear oracle pins width-896 generated energies and exact RecSqrt
coordinates/table outputs at the test boundary. The original D43 native tests use those
energies as fresh test-only local roots, exercise both original paired
outputs, reject replacing the second final frame after the first passes,
and check one-use retirement and budget release. The native clear-root
fixture uses the positive half of its existing signed descriptor; the
clear oracle alone covers high-bit unsigned scalar controls.

The `retained_width_896_interval_paired_evaluation` Rust test drives the
retained producer and evaluator-only native Interval50 exchanges across two
processes. Its deterministic floor row supplies an independent integer
exponent/multiplier oracle. After both staged receipts, test-only terminal files
compare both evaluators' paired masked outputs using locally retained dealer
output masks. The failure cases cover a substituted input owner, a substituted
multiplier frame, asymmetric peer confirmation, a second permit failing after
role 0 stages, and loss of the second receipt. They check no terminal output or
pair authority, spent slots, and zero remaining logical reservations. AES
accounting checks one scan per role and zero scan work for the wrong owner.

### Local generated retained ingress

On Unix, `LocalGeneratedRequest::execute_interval` moves the approved generated
producer's three width-896 backings into the existing managed row acceptance
and native Interval50 ingress. The local scheduler supplies the ordered
successor wires and issuance. The adapter fixes the two dealer links and the
evaluator-only peer link before production; each evaluator keeps its own
retained floors. The generated profile uses the 15,032 guard, and success
requires both Interval50 staged receipts before the adapter retires all owners.

The `generated_managed_interval_*` tests drive the live producer. The independent
Decimal projection oracle in `examples/benchmarks/qwen_sigma_masked_projection.py`
gives a Q12 SiLU code of 2995 for unity input. Alternating signed unity weights
and residuals give floors `[-2, -1, 0, 1]` repeated 224 times, guarded energy
16,376, exponent 13, and multiplier 68,719,476,736. Both evaluator outputs
match. Substituted owner and successor wire are refused, and replay is refused
after success or failure. The last-receipt fault observes role 0's receipt at the
dealer and drops role 1's receipt: no accepted result escapes, and all three
budgets return to zero.

With Rust 1.85.1, the `masked_wire_reference::public_projection` test filter
passed 36 tests with one child entry point ignored, including the unchanged
legacy cross-process tests. `cargo check -p pllm-garble` also passed.

### Generated cross-process conformance

`generated_width_896_cross_process` starts two same-host evaluator processes
with inherited fixed-role dealer and peer sockets. The trusted local fixture
checks the actual gate, up, and residual slices before issuing Seeded
projection material. Each evaluator admits its local projection, position,
guard profile (15,032), issuance, and scheduled successor before the dealer
sends material. Each role imports its own packet, advances the native
projection, applies the ordered correction, and moves the resulting protected
backing locally into the existing managed row and Interval50 stages.

The independent Decimal LUT and integer oracle gives floors
`[-2, -1, 0, 1]` repeated 224 times, guarded energy 16,376, and Interval50
`[13, 68,719,476,736]`. The floor and energy checks use a separate terminal
attempt. In the successor attempt only the terminal Interval50 oracle compares
masked outputs, after the dealer has accepted both staged receipts. Wrong pin,
wrong role, insufficient evaluator budget, and changed gate/up/residual slices
are refused before material I/O. Dropping the second receipt after the first
has staged withholds the pair and both terminal outputs. Tests check spent
attempts, live logical reservations until retirement, zero remaining
reservations, and both child exit statuses.

Rust 1.85.1, `--locked --offline -j1`: the
`masked_wire_reference::public_projection` filter passed 38 tests (two ignored
child entry points). A release build of `masked_projection_probe` also passed
the existing `--row-energy-fixture` diagnostic: four exact energies, 3,584
exact floors, two bound refusals and both late-frame refusals. This covers one
generated fixture under a trusted local issuer. Socket deadlines and supervised
exits are test checkpoints; synchronous preparation has no hard timing claim.

### Generated cross-process RMSNorm through public gamma

The same fixture continues from the accepted Interval50 pair through product,
`TR50,42`, index, inverse lookup, normalization, and public gamma. The original
role-local floors, masks, and links stay with their owners. The live suffix
opens no intermediate; only the terminal test oracle compares outputs after
both gamma receipts.

For the guarded energy `16,376`, the independent integer oracle gives truncation
`255`, lookup index `8141`, inverse code `3931097`, and first-floor row
`[-1920, -960, 0, 959]` repeated 224 times. The fixture binds gamma to the
producer's source, site, and guard, with generated coefficients that include
Q12 codes `13312` and `-32768`. Public gamma and the second signed
floor give `[-6240, 7680, 0, -480, 0, -1, 0, 959]` repeated 112 times. All 896
lanes match; 224 differ from applying a single floor. The final signed
little-endian `i64` row has SHA-256
`b77392e0ea24af20298bf0724f276c4a76d9fe0492d0757ef311cb2bc2807865`.

The late fault drops role 1's gamma receipt after role 0 stages. The dealer
refuses acceptance and replay, neither evaluator emits terminal output,
both children exit successfully, and all three reservation counters return to
zero. Peak logical reservations were 2,691,036 B for the dealer and 1,328,190 B
per evaluator. These are not RSS measurements.

```sh
out=$(mktemp -d target/sigma-rmsnorm.XXXXXX)
CARGO_TARGET_DIR="$out/cargo" RUST_MIN_STACK=8388608 \
  cargo +1.85.1 test --locked --offline -j1 -p pllm-garble --lib \
  masked_wire_reference::public_projection::residual_floor::row_energy::retained \
  -- --test-threads=1
```

The broader `masked_wire_reference::public_projection` filter passed 39 tests,
with two child entry points ignored by the parent harness. This covers the
generated, trusted-local-issuer fixture. It does not qualify a trained
checkpoint, private gamma, or remote deployment.
