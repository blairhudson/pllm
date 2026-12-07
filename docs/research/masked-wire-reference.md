# SIGMA-style masked-wire gated block

The installed component additionally supports experimental two-offset decoder
execution. See the [SDK decoder guide](/sdk/evaluate/paper-operators/#experimental-decoder-execution)
and `benchmarks/research/nonlinear_decoders.py`. Generated Qwen2/Qwen3 tests match
independent integer-oracle prefill/decode logits and KV for the original layouts; SDK and
gateway requests use two authenticated worker processes. The trusted client owns
float/Q24 conversion, fresh online issuance and opaque peer relay. New historical
cost or quality claims require a separate measured cohort; the results below keep
their original local-reference scope.

This independently implemented **bounded component reference** follows the
primary-paper cost audit. It replaces the earlier generic ties-even/Beaver
layout with early-terminated Boolean DPF comparisons, public-gap floor shifts,
the residual SiLU lookup and masked-wire composition. It is not a complete
SIGMA or FuseFSS system. The bounded operator is now
available as `pllm.nonlinear.MaskedWireGatedMultiplyQ12`; its installed SDK
benchmark status is independent of its cost/quality and whole-model coverage.

## Installed operator benchmark

`benchmark_operator(MaskedWireGatedMultiplyQ12(), lanes=64, samples=3)` returns an immutable
`OperatorBenchmarkReport`, with independent integer parity, separate float64
approximation error, both-party raw keys, phase/direction peer frames, local wall
and process CPU measurements, public-table storage and client-boundary estimates.
Unknown full wire and peak memory remain null. `replay_operator_benchmark(report.configuration)`
replays the public configuration. Custom Q24 inputs are checked before issuance
and are not retained in reports; they must be supplied again for replay.
Every sample consumes fresh material. No reusable keys leave the native binding.

The SDK guide is `docs/content/docs/sdk/evaluate/paper-operators.mdx`, the installed
example is `examples/benchmarks/masked_wire.py`, and the saved SDK evidence is
`docs/evidence/research-masked-wire-sdk.json`. These local operator timings are
separate from the historical fresh-process Qwen projection below. Operator
availability does not establish whole-model runtime coverage or replace the retained negative quality result.
The component follows ordinary discovery, serialization and parameter contracts;
benchmark geometry is separate. Historical probe-v1 evidence replays through the
new API with new configuration/SDK digests, without rewriting old measurements.

Implementation:

- `crates/pllm-garble/src/compact_dpf.rs`
- `crates/pllm-garble/src/masked_wire_reference.rs`
- `crates/pllm-core/src/residual_silu_reference.rs`
- `benchmarks/research/masked_wire_reference.py`
- `docs/evidence/research-masked-wire-reference-qwen25.json`

## Primary-source contract

The retained PDF hashes appear in the report. The primary sources are SIGMA
Sections 2.5–2.6, 4.2.2, 5.1, Figure 2/7 and Appendix F; Grotto Sections 5–6;
and Pika's Boolean-DPF lookup/sign correction. Upstream implementations are
not dependencies.

The independent Boolean DPF stops its binary tree at 128 Boolean leaves.
Grotto's suffix-parity comparator visits one child per level instead of
expanding the domain. This version retains **128 secret seed bits plus separate
control bits**. SIGMA instead packs a 127-bit seed with its flag. Its per-party
encoded key size is therefore:

```text
DPF(n,1) = 2^n bits                         for n <= 7
         = 256 + 130*(n-7) bits             otherwise.
```

The CPU AES expansion uses two calls per child, recomputing the control block;
it does not reproduce the paper's half-PRG optimization or GPU throughput.
Keys are freshly issued and never exported through a public reusable evaluator.
The internal comparison key serves only the specified tests within one lane
and one operation. Every lane and subsequent invocation gets fresh material.

### Floor shift with a public gap

For signed `v` in `[-2^(n-2), 2^(n-2))`, add the public offset
`2^(n-2)` before applying SIGMA's positive half-ring GapARS. The offset is
subtracted in the output-mask correction. One Boolean comparison identifies
the low-bit carry; one masked-bit opening converts it to arithmetic shares.
The high wrap correction is determined by the opened masked value's sign and
the secret input mask's sign. It is not silently omitted.

The resulting output is exactly `floor(v / 2^f)` in the same ring. Its
per-party key is `DPF(f,1)+3n` bits. Thus the published **32/7 example is
28 bytes/party** here too. The complete block uses a different **40/12**
contract, costing 1,026 bits per shift. Exhaustive small-ring tests cover all
input masks and gap-valid values; an explicit outside-gap counterexample
demonstrates why the range condition cannot be discarded.

Truncate-and-reduce uses `DPF(f,1)+2(n-f)` bits and preserves the reduced ring.
This block reduces an effective 19-bit Q12 gate to a 13-bit Q6 lookup input.

## Fixed public numeric mapping

The mapping was frozen before twelve fresh public prompts were evaluated:

- Signed 40-bit ring; gate and up enter as **Q24** and shift to **Q12**.
- Gate range `[-48,48]`; up range `[-128,128]`; non-finite/outside inputs reject.
- `T[i] = floor(4096 * (i/64) / (1 + exp(i/64)))`, for `0 <= i < 1024`.
- Let `g=floor(g24/4096)`, `u=floor(u24/4096)`.
- Following SIGMA Figure 7's GPU order, `j=min(abs(floor(g/64)),1023)`.
- Return `floor((max(g,0)-T[j])*u/4096)` in Q12.

The table and bounds are public, mathematical and digest-bound; no private
prompt sets a scale or tail. Moving floor before absolute value introduces
signed asymmetry, retained explicitly rather than repaired with a different
numeric rule. The 1,023 tail entry is zero. Exhausting all admitted Q12 gate
codes proves the effective width and final product's public gap; both Q24
input bounds also fit the 40-bit gap.

The Qwen diagnostic uses a **trusted clear float32-to-Q24 bridge**, then returns
the result to the compiled W8A8 decoder. This is not a protected conversion,
fixed-point linear decoder or upstream-float32 quality comparison. Same-token
decode uses the unmodified control's selections. A separately constructed fresh
runtime verifies every control logit and KV value. The Python integer oracle
checks every native candidate element.

## Party-local protocol and permitted views

The local research dealer knows masks and both parties' preprocessing material.
It receives no online model prompt. The trusted client encodes bounded inputs
with those masks and alone removes the final output mask. Each evaluator holds
only its own non-cloneable keys and arithmetic/Boolean correction shares.

Both evaluators see public parameters, bindings, frame lengths and freshly
masked intermediate values. They do not receive unmasked input/output masks,
the other party's keys, plaintext gate/up values or an opened table index.
The trusted dealer/client must not collude with an evaluator. This stated view
and functional tests are not an independent proof of security.

The composed schedule opens eleven ordered peer phases:

1. Masked carry bits for both input GapARS operations.
2. Their masked Q12 gate/up outputs.
3. The truncate/reduce carry bit.
4. Its masked Q6 output.
5. Masked nonnegative and in-interval bits.
6. A masked clipped absolute table index.
7. The lookup's masked inner-product value.
8. The masked `ReLU - residual` activation.
9. The masked product with up.
10. Its GapARS carry bit.
11. The masked Q12 block result.

The sign and interval predicates share one DPF, but use independent output
masks; only the combined membership share is sent. Opening two comparisons
with a cancelling shared output mask would leak the membership bit.
SelectLin supplies the clipped index; selection supplies ReLU. The lookup
evaluates the **whole public table** locally, never making a private-indexed
remote query. Its Boolean DPF difference is a signed point function. Local
bit-count differences supply sign shares; a fresh masked opening and two
arithmetic correction shares restore the table value with its output mask.
This explicit layout does not implement the paper's seeded distribution.

Masked multiplication expands `(xhat-rx)*(yhat-ry)+rout`; its coefficients are
secret-shared, not published. Adjacent gates bind the same wire mask. Addition
composes ReLU and residual shares directly, with no standalone unmasked
activation or generic Beaver reshare at that boundary.

Frames bind the public context, immutable numeric profile, random issuance,
party, phase and lane count. Public contexts are caller declarations, not
compiler validation or remote attestation. Malformed input/frame, replay,
cancellation and completion burn that party's retained keys. The reference
caller cancels its peer when an attempt fails. There is no authenticated
transport or malicious-result verification.

## Split-carry layout

The experimental `layout="radix"` keeps the same bounded Q24-to-Q12 block and
eleven peer phases. It replaces only the three 40/12 GapARS carry keys. For
masked low word `x` and secret mask low word `r`, split each into two 6-bit
digits. Then `x < r` is the high-digit less-than predicate plus the product of
the high-digit equality and low-digit less-than predicates. This comparison
identity is prior art; see [CrypTFlow2, §3.1](https://arxiv.org/abs/2010.06457).
[SIGMA, §4.2.1](https://petsymposium.org/popets/2024/popets-2024-0107.pdf)
uses a single Boolean DPF for this carry.

Here the dealer XOR-shares three 64-entry Boolean tables, each with its own
fresh output mask. The workers open only the three masked results. Arithmetic
shares of the three masks and the equality-mask × low-mask product let each
worker evaluate its carry share locally. The public gap, wrap correction, input
and output masks, and one-use material lifecycle are unchanged. Each carry now
opens three bits instead of one in the same phase. The full key uses 404 rather
than 1,026 bits per party per shift; the seeded packet uses a different
encoding, so compare the actual serialized packets for that case.

| Seeded complete block, 256 lanes | Original | Split carry |
| --- | ---: | ---: |
| Key packets, both parties | 260,928 bytes | 138,816 bytes |
| Peer frames, both directions | 18,932 bytes | 19,316 bytes |
| Peer phases | 11 | 11 |
| Outputs matching the integer oracle | 1,280 / 1,280 | 1,280 / 1,280 |

These isolated SDK operator runs measure **46.8% less key material**. The
added frame bytes are counted once here; the current HTTP runtime relays
them through the client.

Run a new paired full SDK comparison on the same Qwen workload at the current
100 Mbps down / 40 Mbps up benchmark default with:

```bash
HF_HUB_OFFLINE=1 uv run --no-sync python -m examples.benchmarks.qwen_paper_sdk \
  sigma-radix --wan --rtt-ms 30 --output target/qwen-sigma-radix-wan.json
```

The historical run below used simulated **40 Mbps download and 40 Mbps upload
per party**, with 30 ms RTT per inter-party hop. Both arms used seeded material
and overlapping dispatch. Only the carry layout differed.

| One cold Qwen2.5-0.5B-Instruct SDK request per arm, 4 input / 2 output tokens | Original | Split carry |
| --- | ---: | ---: |
| Party keys (MB) | 595.26 | 316.85 |
| All-link TCP payload (MB, including setup) | 868.80 | 592.13 |
| First token (s) | 925.97 | 866.37 |
| Full request (s) | 1,164.23 | 1,088.84 |
| Client process peak RSS (MiB) | 210.63 | 212.78 |

Both arms returned the same output text and passed the SDK checks for no
plaintext prompt bytes or token IDs sent. Split carry cut all-link traffic by
31.8% and request time by 6.5%. Both still processed 2,280 chunks serially,
with 11 peer exchanges per chunk. The result establishes a traffic reduction
against this PLLM SIGMA adaptation; interactive WAN latency, independent
security review and comparison against a complete FuseFSS deployment remain
open.

## Original raw material accounting

All fields are counted from actual packed secret-payload serialization; metadata
and eventual dealer transport framing are additional. Expanded lookup vectors
and allocator padding are not confused with persistent key payload.

| Component | Bits per party per element |
| --- | ---: |
| Three 40/12 GapARS operations | 3,078 |
| 19/6 truncate/reduce | 90 |
| Shared sign/interval DPF plus two output corrections | 908 |
| Clipped-index SelectLin | 80 |
| ReLU selection | 160 |
| Boolean-DPF lookup and two arithmetic correction shares | 726 |
| Masked multiplication | 120 |
| **Complete block** | **5,162 = 645.25 bytes** |

Bit packing spans lanes. Sixty-four lanes retain **41,296 bytes per party**;
eleven peer phases transmit **6,020 bytes across both directions**, including
their 78-byte frame headers. Admission checks a conservative combined material,
scratch and framing allocation before random issuance; at most 256 lanes and
64 MiB estimated allocation are allowed per attempt. This bounds the local
reference, not full-width decoder execution.

## Measured reference and Qwen-shaped projection

Twelve fresh native processes check **5,136 protected block outputs** against
the independent Python integer oracle. Median-of-process-medians for 64 lanes
is **12.70 ms issuance** and **7.15 ms local online execution**, including both
evaluators and the integer client boundary. These are isolated CPU component
times, not paper-GPU, WAN or full-decoder measurements. One-scalar clear timings
can fall below the timer resolution; no speedup claim uses them.

The compiler counts `24 * 4864 * (39+8-1) = 5,369,856` gated elements. At
256-lane batches, the new layout projects:

| Cost owner / scope | 39+8 tokens | 39+32 tokens |
| --- | ---: | ---: |
| Both parties' raw one-use material | **6.9298 GB** | **10.5453 GB** |
| Per-party raw one-use material | 3.4649 GB | 5.2727 GB |
| Both-direction peer frames | **397.12 MB** | **604.31 MB** |
| Additional client input/output payload if not resident | 134.25 MB | 204.29 MB |
| Historical prepared whole-response covered bodies | 116.84 MB | 178.97 MB |

An 8,192-byte public table per party is additional. Metadata, offline transport
framing, protected float conversions and other decoder operators remain extra
or unknown. The peer projection includes 361.12 MB arithmetic payload and
36.00 MB frame headers at 39+8. Even its peer payload alone exceeds the permissive
whole-response comparator. Raw material distribution is a separate cost; these
figures are neither peak memory nor measured full-wire traffic.

**6.93 GB versus the historical 60.10 GB is an 8.67-fold layout reduction**, not
an apples-to-apples runtime speedup: rounding, precision and approximation all
changed. The 60.10 GB figure still belongs to its original reference; neither
number is a lower bound on SIGMA, FuseFSS or general private inference.

On twelve fresh Qwen2.5 public prompts, the unmodified control preserves every
logit/KV value in all 48 positions. The frozen residual profile has no range
rejections and checks **61,870,080 elements**, but matches only **10/12 prefill
and 34/36 same-token decode selections**. No checked full logits or KV are
bit-exact; worst absolute logit error is **2.7158**, mean top-5 recall **0.9083**.
Zero new swap is observed. This fails the predeclared numeric screen.

**Optimization decision: no-go for recommending this fixed mapping and layout.**
Both fidelity and the selected complete-material/traffic budget fail. The
correct bounded reference remains useful for **opt-in user-driven SDK operator
benchmarks**; poor results should be reported, not hidden. Installed bindings and
typed benchmark reports now expose both layouts through the installed SDK.
The retained checkpoint quality diagnostic remains repository-only and does not
establish whole-model SDK execution or complete-paper coverage.

## Complete-block multi-view fusion

`MaskedWireGatedMultiplyQ12(layout="fused")` implements a scoped CPU adaptation of
FuseFSS's multi-view rewriting. The same original masked Q24 gate supplies its
Q12 rescaling, Q6 lookup-index reduction, and nonnegative/interval predicates.
Each view has the independently masked corrections it requires; input masks and
keys are never reused across lanes or attempts. Lookup, ReLU selection, masked
multiplication and final Q12 rounding remain fully charged.

The eight-phase schedule packs input carries, index-reduction carry and predicate
shares together, then opens the Q12 gate/up and Q6 view together. The remaining
clipped-index, table, activation, product and final-shift phases retain their
original numeric contracts. At one lane, byte padding changes too; reports count
actual frames rather than deriving traffic from rounds alone.

The price is wider keys: direct Q24-to-Q6 reduction needs an eighteen-bit carry
comparison rather than six, and predicates on the original input need thirty
bits rather than twelve. Complete raw key payload grows from **5,162 to 9,124
bits per party/element**. This particular fusion is not a minimum-cost compiler
schedule or a reproduction of FuseFSS's general distribution/GPU implementation.

`benchmarks/research/masked_wire_fusion.py` runs three alternating-order fresh
process pairs at 1, 64 and 256 lanes, with three fresh samples per process. All
**5,778 outputs** agree with the independent integer oracle, and paired float64
approximation errors agree. Zero observed new swap. Evidence:
`docs/evidence/research-masked-wire-fusion-sdk.json`.

| Complete block, 64 lanes | Unfused | Fused |
| --- | ---: | ---: |
| Peer rounds | 11 | 8 |
| Peer frames, both directions | 6,020 bytes | 5,552 bytes |
| Raw keys, both parties | 82,592 bytes | 145,984 bytes |
| Local issuance, median of process medians | 12.87 ms | 23.02 ms |
| Local online, median of process medians | 7.31 ms | 17.51 ms |

At the retained 39+8 geometry with 256-lane batches, keys project **6.93/12.25 GB**
and peer frames **397.12/387.30 MB** for unfused/fused. Client masks, boundary
payload estimates and public tables are separately priced. Process CPU and RSS
include Python; native per-sample timings remain separate. Full wire and
whole-decoder performance are unmeasured. Fewer dependent rounds could matter
under network delay, but these local measurements do not demonstrate that benefit.

```bash
uv run python -m benchmarks.research.masked_wire_fusion \
  --output .artifacts/masked-wire-fusion-sdk.json
```

Compiler-bound tensor execution and transport are the next runtime slice.
Improved numeric mappings need new held-out prompts. Unknown costs remain unknown
and offline costs remain charged.

## Reproduction and remaining gates

```bash
uv run python -m benchmarks.research.masked_wire_reference \
  --output .artifacts/masked-wire-reproduction.json
cargo test --locked -p pllm-core -p pllm-garble
uv run pytest -q tests/test_masked_wire_reference.py
```

The Python command builds the native example, runs fresh-material native cases
in twelve fresh processes, then executes the clear same-token checkpoint
diagnostic under the existing host-memory/swap watchdog. It never activates a
Pipeline choice. Public sources must already be available in the shared model
and paper caches. Existing evidence files are not overwritten.

The reference still needs numeric fidelity, complete operator cost improvement,
independent cryptographic review, protected input conversions or an admitted
fixed-point decoder, compiler validation, independent issuance and role transport.
FuseFSS's general fused schedule, the rest of SIGMA's transformer, and paper GPU
benchmarks remain separate work. These results cannot reject all constructions
from either paper.
