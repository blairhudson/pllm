# NEXUS SEAL: two serial query heads

Generated CPU control only. Baseline: `2616db6b` implementation, `f4f79ecc`
qualification, and `target/qwen-resource-runs/nexus-seal-2616db6b.json`. The
trained baseline is local layer 0, Q head 0, KV head 0, four prefill rows and
one decode row, two selected tokens. Its **observed** aggregate sampled RSS
was **7,881,621,504 B (7.34 GiB)**, leaving 708,313,088 B to the 8 GiB sampled
ceiling. This is neither a two-head measurement nor an instantaneous bound.

## Pinned boundary and generated control

- `qwen_thor_diagonal_attention.py` installs one hook, feeds back head 0 only,
  binds the model/revision/layer/head and opens one two-exchange session.
  The external supervisor owns both the client/model worker and isolated
  evaluator. `nexus_seal_role_check.py` pins checkout-vs-installed origins,
  loader/content, interpreter isolation/cache modes and native artifacts.
- `ckks_provider._options` rejects four NEXUS exchanges; `_serve` expects
  `header + Q + K + V` on **every** encrypted-attention exchange and uses
  transport ordinal directly as phase index into the two shapes. NEXUS never
  installs `resident_pair`; that branch and its encrypted anchor implement
  the polynomial arm, which the client explicitly rejects with NEXUS. Calling
  `open_session` twice creates two key sets; resetting an ordinal would bypass
  one-use state. The fixed **circuit** can share one key set: degree 32,768,
  16,384 slots, 14 rescale levels, scale `2^40`, rotations `(4,32,256)`, one
  relinearization key and unchanged relative-K, repeated-square and output
  layouts. Neither the arithmetic nor key geometry depends on head identity.
- `nexus_seal_serial_heads.py` tests the smallest dispatch seam: map
  ordinals `0,1,2,3` to `(prefill,0), (prefill,1), (decode,0), (decode,1)`
  and install **one phase-local K/V pair** with the first Q. The second Q
  uses that pair, then drops it. Decode installs a new full-prefix pair;
  this does not implement cross-phase encrypted cache or a second key domain.
  Setup is represented by one reference client and provider with one
  arithmetic instance. Tests use clear slots, real request/reply state and
  actual NEXUS packing/circuit; no keys are generated or serialized. They
  compare 640 opened context lanes with separate dense causal softmax and
  scalar NEXUS recipe references, check rotations, count four Q plus two K
  plus two V imports, and check last-reference retirement in the fixture.
- The outer phase/head and the inner session/binding/ordinal are checked
  before the evaluator loads operands. Wrong head, extra K/V, stale
  session/binding/phase, replayed query/reply and circuit failure burn state;
  EOF requires explicit owner close and retirement. These are local lifecycle
  checks: the ordinal header does not authenticate ciphertext contents, and a
  trusted client can still mislabel Q or supply wrong K/V in a correctly formed
  first request. Per-head numerical references catch such mix-ups in the
  qualification harness. Last-reference release is not native pool release or
  secure erasure.

## Coexistence estimates (bytes)

| Window | Distinct logical backings and serialized capacities |
| --- | --- |
| Client setup | Model/FP32 state, SEAL context, key generator, public key and secret; one 4,194,304 B secret coefficient payload. Galois and relin objects generated in turn alongside saved frames. The client retains its encryptor/decryptor, not the native switching-key objects. |
| Public import | Parameters 512 B, public key 8,392,704 B, Galois bundle 377,688,064 B, relin 125,898,752 B: 511,980,032 B total frame capacity for one evaluator key set. Client retains unsent frames as each popped frame is encoded; its socket send can overlap evaluator receive, file load and deserialized keys/context. Baseline charges `2 × largest = 755,376,128 B` for ingress workspace, plus a separate 755,376,128 B temporary-frame cache/disk allowance. Actual copies, compression, allocator and OS lifetimes still need accounting. |
| Head evaluation | One live Q and one K/V pair, each at most one input frame of 7,868,416 B (pair 15,736,832 B). Rotated/reduced scores, exponential weights, denominator, inverse, weighted V, aligned multiply, rescale, and output scratch belong to **one** circuit. Baseline's `32 × input frame = 251,789,312 B` is a workspace charge, not a measured live count. No second Q, second workspace or old-phase K/V overlaps. |
| Request/reply | Inner request 23,605,329 B (first head) or 7,868,497 B (second); client join or socket framing plus original request, or receiver chunks plus joined payload, can hold about two message copies **per role**, before headers, socket buffers and SEAL file/native scratch. Evaluator uses memoryviews for splits. Each inner terminal reply is 528,465 B; evaluator serialization and outer encode may overlap, then client loads/opens one reply. K/V can coexist with the first reply/open and with the next Q encryption. No old wire buffer needs to survive into the next exchange. |
| Between heads / phases | At most two retained input ciphertexts between heads, none between phases. One opened prefill head is 2,048 B of float64, two are 4,096 B (decode: 512 B and 1,024 B). Packing uses transient Python lists of 16,384 slots per operand; on the second head the reused packer also builds clear K/V lists and drops them before exchange, without a second encryption or import. Full decrypted slots and median scratch are transient. |
| All phases / exit | Supervisor and monitor, model/client worker and one isolated evaluator can coexist. Only the evaluator owns the imported public evaluation material and circuit workspace; only the client has the model, clear activations and decryptor. Include client/control/result pipes and sockets, checkpoint page cache, SEAL scratch/files, pool high-water retention and role destruction. Ownership runs through confirmed exits and publication, even on refusal. |

The baseline budget uses the matched **5,194,514,432 B** client RSS basis
(historical `/usr/bin/time -l`, not simultaneous), plus evaluator keys,
`max(755,376,128, 251,789,312)` workspace, and **301,989,888 B**
runtime/context/RNS allowance, then adds 25%: **8,454,825,600 B (7.87 GiB)**
estimated process peak, just 135,108,992 B below the cap. Serial dispatch
keeps the same key and circuit geometry; it adds a pair lifetime during the
first open/second encryption. As a sensitivity, charging a whole additional
full-sized pair on top of the original quote gives **8,474,496,640 B** after
margin (115,437,952 B below cap). Neither estimate proves fit: changed
overlap, context/pool high water, role transport and destructors can exceed
these charges. Confirm phase-inclusive pricing before reusing or changing the
one-head launch quote. Estimated two-head inner traffic is 65,061,512 B for
four request/reply exchanges (no outer framing), plus one setup; measured
one-head traffic was 560,248,500 B including 511,980,352 B of setup.

## Gate for later trained 4+2

1. Add an opt-in four-exchange **NEXUS-only** schedule to both actual socket
   roles, preserving the one-head route and all other layouts. Bind model,
   revision, layer, ordered head pair, KV group and schedule to the fresh
   session; verify both Q heads map to KV head 0 from locked metadata. Use one
   key generation/import and SEAL's real scale correction. Exercise the
   actual transport under bad head/order, stale state, failure and EOF,
   proving bounded requests, no partial phase feedback, zero old-phase
   K/V and confirmed role retirement. Refresh both role/source provenance
   checks to the exact reviewed code and artifact hashes before execution.
2. Freeze offline interpreter, native dependencies, import roles and the
   pinned local snapshot identity. Keep the independent FP32 pass. Use
   prompt IDs `[785,3974,13876,38835]`; feed back **both** layer-0 contexts
   in each phase and match the two selected IDs `[34208,916]` against FP32.
   Record per-phase **and per-head** score ranges (`|shifted| ≤ 2`), reciprocal
   convergence (`|1 − denominator| < 1`), context lanes (256 + 64 per head),
   approximation versus independent FP32 (≤ `1e-4`), CKKS versus clear
   recipe (≤ `5e-5`), output level/scale and operation counts. Count
   one setup, four opens, eight input ciphertexts and all-link bytes.
3. Validate the simultaneous phase/role quote, including native SEAL pool,
   transport and failure/exit overlap, against the existing cap before a
   serialized attempt. Preserve preflight and post-import launch checks,
   evaluator admission, the 180 s worker deadline, normal pressure,
   unchanged headroom policy, zero Swapouts and zero swap-used growth, and
   **≤ 8,589,934,592 B aggregate sampled RSS**. The one-head launch floor
   was 11,272,057,760 B and the ongoing floor 1 GiB. Record role-labeled
   samples from startup/key import through both phases and retirement,
   including peak aggregate and minimum available; keep the external
   monitor active through cleanup and publication. Require clean child exits,
   scratch removal and a new report published only after final acceptance.
   Sampling at 100 ms can miss transients; a low reading does not replace
   the workspace/lifetime audit.
