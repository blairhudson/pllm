# NEXUS SEAL: two serial query heads

Socket integration validated with generated CPU data. Baseline: `2616db6b`
implementation, `f4f79ecc` qualification, and
`target/qwen-resource-runs/nexus-seal-2616db6b.json`. The
trained baseline is local layer 0, Q head 0, KV head 0, four prefill rows and
one decode row, two selected tokens. Its **observed** aggregate sampled RSS
was **7,881,621,504 B (7.34 GiB)**, leaving 708,313,088 B to the 8 GiB sampled
ceiling. This is neither a two-head measurement nor an instantaneous bound.

## Socket and benchmark boundary

- Default `--nexus-softmax` still feeds back head 0 using operator
  `nexus_diagonal_attention`, two exchanges, and `Q + K + V` per phase.
  `--serial-heads` selects `serial_nexus_attention` on the supervised route.
  The existing locked reader verifies config and shard digests; serial
  dispatch binds the config digest, model/revision, layer, ordered Q heads,
  KV head, Q/KV counts, head width and phase shapes into the fresh CKKS session
  alongside its cryptographic parameters. The loaded geometry is checked in
  the layer-0 hook: 14 Q heads, two KV heads, seven Q heads per KV head,
  mapping both Q heads 0 and 1 to KV head 0. The hook opens and checks both
  contexts against their own clear recipe and eager FP32 before layer feedback.
- The new operator keeps one setup and one unchanged arithmetic circuit:
  degree 32,768, 16,384 slots, 14 rescale levels, scale `2^40`, rotations
  `(4,32,256)`, one relinearization key, and the same relative-K,
  repeated-square and output layouts. The polynomial resident-cache arm
  still owns its distinct anchor/cache path.
- `ckks_provider.py` and `nexus_seal_serial_heads.py` map transport
  ordinals `0,1,2,3` to `(prefill,0), (prefill,1), (decode,0), (decode,1)`
  and install **one phase-local K/V pair** with the first Q. The second Q
  uses that pair, then drops it. Decode installs a new full-prefix pair;
  no encrypted K/V survives across phases. Tests use a real inherited-style
  socket pair, `open_session`, `Connection`, evaluator entry and frame codecs
  with fake setup/slots and actual NEXUS packing/circuit. They compare 640
  opened lanes against dense causal softmax and scalar recipe references,
  check rotations, and observe one mock key exchange and four Q plus two K
  plus two V imports. Model-hook tests cover swapped heads and second-head
  failure with unchanged output and phase records.
- The outer phase/head and the inner session/binding/ordinal are checked
  before the evaluator loads operands. Wrong head, extra K/V, stale
  session/binding/phase, replayed query/reply and circuit failure burn state;
  premature EOF retires the evaluator with a failure exit. These are local lifecycle
  checks: the ordinal header does not authenticate ciphertext contents, and a
  trusted client can still mislabel Q or supply wrong K/V in a correctly formed
  first request. Per-head numerical references catch such mix-ups in the
   qualification harness. Last-reference release is not native pool release or
   secure erasure.
- The supervisor still owns the client/model worker and isolated evaluator.
  Serial mode checks controller provenance before checkpoint admission and
  evaluator provenance before its socket entry. `nexus_seal_role_check.py`
  checks checkout versus installed origins, source/native loaders, provider
  bytes, helper parity, interpreter isolation and cache flags. Both roles
  pin the same new provider source; one-head checks retain historical pins.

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
first open/second encryption. The serial quote charges a full extra pair
(15,736,832 B) before the same 25% margin: **8,474,496,640 B (7.89 GiB)**,
**115,437,952 B (110.09 MiB) below the 8 GiB cap**. Head evaluation and both
roles' first-request staging (up to four copies, 94,421,316 B combined before
headers) fit in the quoted ingress-sized workspace alongside the same
251,789,312 B circuit charge; the old and new Q never run concurrently.
The serial launch floor is **11,291,728,800 B**, including the unchanged
host reserve and cache allowances. This is an estimate. SEAL pool high water,
native copies and destructors still need live confirmation. Estimated two-head
inner traffic is 65,061,512 B (four exchanges, excluding outer framing);
measured one-head traffic was 560,248,500 B including 511,980,352 B of setup.

## Checkpoint-free live control

After the artifact check, independent review and exclusive native slot, use
the normal `nexus_seal_preflight --serial-heads`, then
`qwen_thor_diagonal_attention --generated-serial success --output NEW.json`
(both modules under `examples.benchmarks`). The separate `--generated-serial
fault` attempt mislabels the second prefill head. It must get a framed refusal,
retire the evaluator with status 1, skip decode, and leave no output. A generic
setup error or disconnect is not evidence of the targeted refusal. Neither
mode accepts a checkpoint. Success requires one setup, four exchanges, eight
encrypted inputs and all 640 independently checked context lanes.

The existing supervisor labels its own controller-plus-owned-process sampled
RSS as `startup`, `setup`, `prefill`, `decode`, `retirement`, and `retired`. The
setup window includes client key generation and worker/evaluator public-key
transfer. During prefill and decode both workers coexist with the supervisor:
one circuit, one Q at a time and one phase-local K/V pair, including the
first-reply/second-encryption overlap. At retirement the last role objects,
native pools, sockets and temporary files can still be live; `retired` is
sampled after child waits and scratch removal. The fault logs the sampled
phases on refusal. Each phase peak is a maximum of same-window aggregate
samples, not a sum of independent role peaks or a continuous RSS guarantee.

Keep the full serial quote as a conservative estimate even though generated
work has no loaded model or checkpoint cache: **8,474,496,640 B**
estimated, with **115,437,952 B** slack to the sampled 8 GiB limit. The
launch floor remains **11,291,728,800 B**; normal pressure, 1 GiB ongoing
reserve, zero swap-used growth and unchanged Swapouts apply at 100 ms
sampling. The supervised worker/role window remains 180 s. No generated
live RSS measurements exist yet.

### Restore requirements

Use a clean disposable checkout and an isolated Python 3.13 environment.
The historical installed `pllm/_native.abi3.so` matches the full `3c85c3f2`
pin and its installed SHA-256/size `RECORD`; copy only those verified bytes
into the disposable checkout. Install TenSEAL 0.3.17 from the locked CP313
arm64 wheel; its `_sealapi_cpp` must match `218c23e6`. Leave the primary
checkout and environment untouched.

The historical installed runtime has provider `8373cfce`; the reviewed
serial source is `a30911ea`. No inspected retained ordinary wheel contains
serial `a30911ea` plus native `3c85c3f2`. The evaluator still needs an
ordinary wheel install that passes both pins and all seven helper comparisons.
Do not overlay the installed provider or native by hand. If a later normal
wheel built from reviewed source cannot reproduce `3c85c3f2`, review it as
a separate replacement artifact: bind the exact source revision, wheel SHA,
installed `RECORD`, native SHA and interpreter/platform to the evaluator role;
retain `a30911ea`, helper parity and TenSEAL pins; independently check the
replacement's CKKS parameter geometry before approving any explicit new
evaluator-native pin. The controller's historical pin remains separate.

## Gate for later trained 4+2

1. Independently review the live scope, including phase/role memory, levels,
   termination and artifact custody. Check both roles offline on the frozen
   interpreter and checkout before running. From the checkout root, run
   `nexus_seal_role_check.py controller SITE --serial-heads` under
   `-B -X pycache_prefix=/dev/null` with checkout `PYTHONPATH`, and
   `nexus_seal_role_check.py evaluator SITE --serial-heads` under
   `-I -B -X pycache_prefix=/dev/null`. The present checkout native artifact
   fails the historical native hash; isolated installed provider is still
   the old source and fails the new pin. Provide the reviewed pinned
   artifacts in their respective environments before execution.
2. Freeze the pinned local snapshot identity. Keep the independent FP32 pass. Use
   prompt IDs `[785,3974,13876,38835]`; feed back **both** layer-0 contexts
   in each phase and match the two selected IDs `[34208,916]` against FP32.
   Record per-phase **and per-head** score ranges (`|shifted| ≤ 2`), reciprocal
   convergence (`|1 − denominator| < 1`), context lanes (256 + 64 per head),
   approximation versus independent FP32 (≤ `1e-4`), CKKS versus clear
   recipe (≤ `5e-5`), output level/scale and operation counts. Count
   one setup, four opens, eight input ciphertexts and all-link bytes.
3. Use `nexus_seal_preflight --serial-heads` and the benchmark's
   `--nexus-softmax --serial-heads` in a serialized attempt only after review.
   Preserve preflight and post-import launch checks, evaluator admission,
   the 180 s worker deadline, normal pressure, 1 GiB ongoing reserve,
   zero Swapouts and zero swap-used growth, and
   **≤ 8,589,934,592 B aggregate sampled RSS**. Record role-labeled
   samples from startup/key import through both phases and retirement,
   including peak aggregate and minimum available; keep the external
   monitor active through cleanup and publication. Require clean child exits,
   scratch removal and a new report published only after final acceptance.
   Sampling at 100 ms can miss transients; a low reading does not replace
   the workspace/lifetime audit.
