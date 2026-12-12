# Maverick streaming admission

Scope: pinned Qwen2.5-0.5B-Instruct, eight prefill positions and one cached
decode position. Logical byte estimates below are not measured peak RSS or
permission to run the trained audit.

| Phase | Live owners and quote |
| --- | --- |
| Existing Python authenticated capture | No model mmap. `authenticate` reads through buffered file I/O in at most 1 MiB chunks; allow 3 MiB for previous bytearray plus new read bytes and conversion. Captures keep 29,824,768 bytes of layer BF16 weights, norms and biases plus 16,128 bytes of embedding rows. Add parsed header, Python object overhead and two header copies, plus framework/import baseline. The full 988,097,824-byte shard is streamed through OS cache; do not count it as a pinned process allocation or subtract it from host pressure. |
| Existing Python Q8 import | Torch layer parameters alias captured BF16 buffers through `assign=True`. All seven Q8 matrices can remain live: 119,275,520 bytes (113.75 MiB). Conservative per-matrix conversion scratch is 66.5 MiB (two f64-sized arrays for the largest matrix), plus 16.625 MiB for the f32 promotion and 4.15625 MiB for a full bool mask if present. Add to retained capture and measured imported-process baseline. |
| Existing Python prefill and cached decode | Same BF16/Q8 owners; independent direct contraction adds a 33.25 MiB f64 matrix copy, then short position-by-output arrays (largest 311,296 bytes per int64 array) plus framework attention/MLP scratch. Two BF16 K/V caches retain 9,216 payload bytes at nine positions; allow previous and resized storage to overlap. One process, one Torch intra-op thread; linked libraries may allocate threads, allocator arenas and scratch independently. No verifier inventory in this experiment. |
| Sealed Rust import | No weight mmap. `PublicFile` retains unlinked file descriptors; writes/positional reads use fixed buffers. Existing ingress quote owns metadata, original canonical plan, parser workspace, and one admitted 1 MiB chunk window. Caller buffer capacity, startup owner, native stacks and file cache are additional. Count both local source and sealed-copy storage on disk; whole-source authentication is still required. |
| Sealed Rust single BF16 tile | After import, one borrowed `RawTensor`, one charged tile with 32,768-byte Q8 payload, 128-byte row scratch, and **one** 4 KiB `RawWindow` at a time. `serial_tile_quote` includes charged move/result/control slots; the original reader also charges external guard bookkeeping. No NumPy, Torch, or capsule owners. Source columns are read by checked positional I/O; nothing maps an entire shard. |
| Potential serial verifier | `AllocationPlan::bounded()` reports 6,479,872 logical bytes per capsule including input overlap/scratch, before the compiler bridge charge, resident source, reductions and transcript. Four pairs per prefill tile; bounded allocation alone does not prove safe reuse. At 3,640 tiles, an eager one-capsule-per-tile plan would reserve 21.97 GiB simultaneously; one per pair would reserve 87.87 GiB. Even the public encoded payload alone is 9.14 GiB at one per tile. These are inventory arithmetic, not peak measurements or a recommendation to hold eager inventory. |

Process quote for a **serialized** scoped run is the measured idle process
baseline plus the maximum overlapping phase above, retaining each owner that
actually crosses a phase boundary. For a configuration using mmap instead,
add each simultaneously live mapping's page-rounded **touched** extent when
measured; take its full file extent as a conservative upper bound until
touch/retirement is measured. No mmap-residency savings are assumed here.
Run one worker and no concurrent cases for the smaller qualification. For
multiple processes add their live quotes, including each process baseline and
any transport ingress buffers; avoid taking credit for shared pages without
measurement. An allocator can retain freed pages. Require observed aggregate
RSS, host headroom, pressure, and swap checks rather than treating this
inventory as a physical bound.

## Stop/go and next verification boundary

- Keep whole trained audit at 24 GiB available at launch, 16 GiB ongoing
  available, 8 GiB sampled aggregate RSS, and zero swap-outs. The observed
  10.42 GiB launch availability missed the existing floor by 13.58 GiB. Use an
  otherwise-idle host with enough **available** headroom or a larger host.
- Smaller useful slot: synthetic sealed single-tile test, source-pin and
  phase/geometry rejection plus an independently computed row dot. A separate
  header-only probe can count candidate geometry without reading learned
  payload. An authenticated learned-row trial, if separately admitted, may
  stream and hash the exact whole source while retaining one tile or row and
  public bounded input; identity and tile bounds qualify only that tile/row.
- `DecoderSchedulePin` binds the original prefill/decode operations, cache
  declarations, and feedback semantics. It is one input to a future request
  transcript. Bind a fresh request, exact step and two-position schedule,
  input/KV commitments, accepted claim identities, nonlinear/residual checks,
  and final private selection to that transcript. Decode's one position needs
  a reviewed pairing contract. Reject missing/duplicate/reordered receipts;
  cancellation or lost receipt burns the attempt and leaves no token or KV
  publication. Account soundness across all allowed attempts before release.
- BF16 tile source binds a declared bias extent as metadata. Bias execution,
  activation binding, integer no-wrap over actual inputs, wide reduction,
  post-attention normalization and MLP composition, and independent trained
  parity remain separate gates. The BF16 source has no protocol publisher.

## From generated Q/K/V to one trained request

Both `bf16_projection::tests::sealed_bf16_qkv_` tests passed in the
eight-test native BF16 projection suite. The generated fixture seals its
entire original inventory once. All three
projections borrow its first-norm reader; matching pins from a second reader
are insufficient. The existing 64×64 Protocol-2 capsule handles 64 Q, 32 K,
and 32 V pairs in one ordered local attempt horizon. Each accepted tile is
lifted only after a per-row, per-position no-wrap check, then summed wide and
rounded once. All 4,096 BF16 words matched the independent integer oracle.
Final-V reply corruption, receipt loss and cancellation each withheld all
three projections and retired their charges.

Keep the same sealed source owner and tile verifier for the trained path.
The generated role binder expects Q/K head norms, 128-wide heads and no
bias, so it cannot admit Qwen2.5. The next parity seam after the generated
gate is a generated biased Q/K/V fixture with 64-wide heads and direct
reshape-to-RoPE edges. Bind the original bias extents and the exact rounding
order before admitting those edges. Check signed Q16 reductions and separately
compare eager-BF16 bits; successful integral reduction does not guarantee
parity with eager BF16. Then replace the fixture-sized input/reducer buffers
with funded bounded traversal for Q/K/V at original widths. The trained
prefill Q/K/V grids require 1,008 pairs; the seven layer projections together
require 14,560.

The complete layer also needs verified Q/K RoPE, cache append and causal
attention, BF16 O projection and the first residual, then post-attention
RMSNorm, gate/up, SiLU and product, down projection and the second residual.
Reuse the source-bound tile traversal and signed reducer for the remaining
linears. Existing first-norm and attention fixtures have narrower operand
contracts; do not substitute unbound activation slices between stages.
Check both prefill and one cached decode against independent numeric and KV
oracles before attempting layer chaining, the tied head and private token
selection.

The local 128-attempt horizon is not a request transcript. A consuming
request owner must bind the sealed schedule and request nonce to ordered
phase/layer/operation/tile/slot receipts, operand and private feedback
lineage, and tentative KV/token state. A receipt loss, replay, extra attempt
or cancellation burns the request; release token and KV together after
terminal acceptance. Price a finite horizon including decode and the head
before the first issuance. The [batch candidate](maverick-window-batch-candidate.md#4-proposed-codes-security-horizon-and-conditional-budget)
illustrates a conditional per-batch union bound; its FP8 candidate
parameters and premises do not transfer to this BF16 geometry. Prove the
bound for the actual codes and adaptive transcript, budgeting code and other
failure events separately and covering repeated-mask-query privacy. The
generated identity codes supply numerical and lifecycle evidence only.
