# What transfers to a common open-weight workload?

2 December 2026. The [ten source contracts](../../../paper/methods/README.md),
[canonical Python recipes](../../../examples/papers/README.md), and
[coverage audit](../../../paper/TEN-METHOD-COVERAGE.md) identify which parts of each
method PLLM implements. These examples illustrate the difference between a
trained request, a feasibility refusal and an operator experiment.

| Adaptation and rationale | Numerical, trust and output consequences | Highest evidence used here |
|---|---|---|
| **GKM on Qwen**: replace the original Llama checkpoint with the common Qwen checkpoint. Retain two workers, full sharing, public lookup, client-local decoder regions and request-end verification. | Q11 signed weights, checked ring64 linear computation and binary32 boundaries; tentative IDs are unavailable to the caller until verification. Neither original Llama quality nor malicious-worker security follows from a passing numerical test. | [Historical 4+2 trained response and ordinary report](../gkm-sdk/qwen-response.md); [separate quality smoke](../gkm-sdk/quality-smoke.json). On the current build, [size-eight linear core](gkm-linear.json): 24/24 outputs match the independent integer and binary32 oracle across three samples. |
| **PUMA-inspired clipped softmax on prepared PLLM**: put the [§4.3 approximation](https://arxiv.org/abs/2307.12533) in the ordinary client-owned attention path. | Public checkpoint, W8A8 masked linear stages, client-local attention and KV state, offline preparation. Uses FP32 clipped weights and reciprocal normalization. | [Paired SmolLM2 32+2 measurements](#puma-inspired-clipped-softmax-on-prepared-pllm). Both arms completed. Output text differed; the timings do not establish a speedup. |
| **Replicated PUMA with public weights**: use three replicated-share workers and `weights="public"` because both candidate checkpoints are published. Keep private token feedback and full-vocabulary selection. | Drops weight confidentiality. Qwen RMSNorm epsilon `1e-6` would encode to zero: use `2^-18`, keep each source-order multiplication/truncation and require bounds on all stochastic results ([numeric choices §3](../../reproduction-contracts/shared-profile-resolution.md)). This changes model numerics; quality needs a trained comparison. | No accepted trained request. The [four-lane raw ring product](puma-ring-product.json) matches independent multiplication modulo `2^64` on 12/12 outputs. It omits truncation and model execution. Its three local roles each send 32 logical payload bytes; no network transport was measured. |
| **FuseFSS-derived rescale**: isolate signed truncation and sign extension to compare fused/unfused evaluation on CPU. Keep floor and PLLM's ties-even extension in separate groups. | Trusted in-process dealer and two one-use evaluators. Signed 16-bit inputs, shift seven, 64 lanes; check rescaled value and original sign. No GPU, independent transport, general compiler or model-quality claim. | [All 12 controls](fusefss-shared-rescale.json): 384/384 integer outputs exact per configuration (three samples). For compact DCF with floor rounding, fusion cuts peer rounds from two to one and local frame bytes per direction from 668 to 334. Raw key payload **increases** from 41,088 to 59,776 bytes per evaluator. Median local online time was 0.240 ms unfused and 0.365 ms fused. |
| **CacheMir-inspired encrypted cache**: execute native interleaved placement over CKKS and read encrypted attention across K-tile and V-group boundaries. | Two heads, five tokens, periodic eight-slot layout, bounded polynomial softmax. Evaluation receives no decryption key. | [Encrypted KV and attention](cachemir-encrypted-interleaved-cache.json). |
| **ROSETTA-inspired affine lookup**: use encrypted selector bits to rotate an encrypted affine accumulator. | Four dyadic segments and four cells per segment in exact BFV; index bits and local coordinates are supplied encrypted. | [Encrypted reciprocal lookup](rosetta-encrypted-affine-lookup.json): 48/48 exact fixed-point outputs, maximum absolute reciprocal error `0.00902`. |

### All ten adaptations on Qwen2.5-0.5B-Instruct

See [one runnable Python example per paper](../../../examples/papers/runnable/README.md)
for setup, commands, and the prompt-privacy boundary of each run.

The [framework paper](../../../paper/manuscript.md#33-measurements) uses the
matched [simulated WAN runs](qwen-sdk-wan): one full SDK request per case on
Qwen with four input tokens and two greedy output tokens, public weight
bundles staged before timing, and 100 Mbps down / 40 Mbps up per party with
30 ms RTT on the provider links. The `puma.json` report includes the prepared
control and clipped-softmax case. The four auxiliary evaluator links stay
local and are omitted from the message-body and provider CPU totals. The
[completed SIGMA retry](qwen-sdk-wan/sigma.json) used the same request and
WAN settings on a later SDK build, after two attempts stopped on host memory
pressure. Earlier unshaped runs and the operator probes below have separate
measurement scopes.

For these three methods, the best full-request evidence has different scope:
[seeded GKM](#seeded-gkm-on-the-matched-wan-request) completes the verified Qwen
request on two CPU workers, with fresh verification publication charged in the
request. The full protected [FuseFSS 4+2 decoder](../../research/fusefss-sdk-reference.md#paper-1-geometry-pinned-qwen-42-pricing)
passes cumulative and 64 MiB batch-transport pricing. The host disk gate
stopped it before role launch; the WAN row measures a rescale adaptation.
[Maverick's two-level verifier](#maverick-coded-projection-in-a-separate-process)
has a live tile result; the WAN row omits the batch verifier and local evaluator
traffic. These rows compare PLLM adaptations rather than the published systems.

[GKM](../gkm-sdk/qwen-response.md), [PUMA](puma-prepared-qwen-0.5b.json), and
[SIGMA-inspired masked-wire gating](../../research/nonlinear-decoders.md#completed-seeded-material-response-pair)
have completed Qwen generation. The table below records eight separate operator
checks driven by tensors from one local FP32 Qwen forward pass. See
[live generation](#live-qwen-generation-with-seven-local-adaptations) for
operators that have also been exercised inside the decoder.

| Adaptation | Qwen inputs and checked result |
|---|---|
| SIGMA | Masked-wire `SiLU(gate) × up` on 32 channels of the last token. All 32 fixed-point results exact; maximum error vs. float SiLU product `0.00196`. |
| FuseFSS | Floor rescale from Q24 to Q12 on the corresponding 32 gated MLP activations. All 64 floor/sign outputs exact. |
| Maverick | Full 896×896 layer-zero query projection and one real activation, quantized to i8. All 896 integer dots exact; dequantized projection with source bias differs from FP32 by at most `0.038`. |
| BumbleBee | One actual prompt token in a rebased 32-row vocabulary block, with 32 embedding features. BFV PackLWEs and party-local conversion match all 32 i8 coefficients exactly. |
| NEXUS | Repeated-squaring CKKS softmax on an eight-score causal row. Eight outputs within `0.0002` of softmax on the adapted scores. |
| THOR | Square/normalize CKKS softmax on the same row. Eight outputs within `0.0002` of softmax on the adapted scores. |
| CacheMir | Selected two-feature post-RoPE Q/K slice and matching V from one GQA group, with Qwen's attention scale. The fifth append crosses both packing boundaries. All 8,192 slots agree with the dense approximation within `0.00001`. |
| ROSETTA | BFV affine reciprocal on the eight max-shifted causal denominators from one Qwen attention head. All eight fixed-point outputs are exact; max error vs. the reciprocal of the original denominator is `0.00686`. |

NEXUS and THOR center the score row and divide it by eight to fit the existing
CKKS domain. This changes clear softmax probabilities by up to `0.0827` before
encryption. CacheMir's coordinates were selected to fit its small-score profile.
ROSETTA uses client-side segment/coordinate encoding before the encrypted
lookup. These single-run checks cover the named operators and give no
whole-model quality or serving comparison.

Use the `quality` and `he` extras, with the pinned checkpoint already cached:

```sh
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 \
  uv run --no-sync python -m examples.benchmarks.qwen_paper_operators \
  --output target/qwen-paper-operators.json
```

The [ordinary benchmark output](qwen-paper-operators.json) includes native
oracle checks, approximation errors and operator timings.

### Live Qwen generation with seven local adaptations

Seven local experiments replace an operator in the embedding or first decoder
layer during both prefill and cached decode. Each takes the same four-token
public prompt `The quick brown fox` and generates two greedy tokens, feeding
the first token back through the decoder to produce the second. All seven
returned ` jumps over` (IDs 34208, 916), matching the FP32 control.

| Adaptation | Live replacement and checks |
|---|---|
| [Maverick](qwen-generation-maverick.json) | Full 896×896 query projection; all 4,480 signed integer dot products matched the clear integer oracle. The live path uses their dequantized results plus source bias. |
| [ROSETTA](qwen-generation-rosetta.json) | BFV affine reciprocal normalizes one head. Five decrypted outputs match the fixed-point oracle exactly. The host computes the exponentials and encodes the denominator; there is no CKKS-to-index conversion. |
| [NEXUS](qwen-generation-nexus.json) and [THOR](qwen-generation-thor.json) | CKKS normalizes five causal rows for one head, at visible lengths 1–5. The host fits scores into the CKKS range, removes padding, and renormalizes decoded weights. Range adaptation changes clear softmax by up to 0.295; CKKS outputs match their adapted profiles within `0.0002`. |
| [CacheMir](qwen-generation-cachemir.json) | Encrypted K/V persists from prefill to decode. The fifth append crosses both packing boundaries (K: 2→3, V: 2→4). The final row of each phase consumes two features from each of two query heads. All 8,192 slots per read match the dense slice oracle within `0.00001`. |
| [BumbleBee](qwen-generation-bumblebee.json) | BFV PackLWEs and party-local conversion recover all 896 INT8 embedding features for each prompt token and the generated feedback token. All 4,480 codes match exactly; the dequantized vectors differ from FP32 by at most `0.000233`. |
| [FuseFSS](qwen-generation-fusefss.json) | An in-process dealer and two evaluators fuse Q24→Q12 floor rescale and the sign predicate on 32 gated MLP channels per token. All 320 integer results match the clear oracle. Reconstructed Q12 values replace the float values before the down projection, changing those channels by at most `0.000242`. |

These are single-prompt local Transformers experiments with PLLM operators.
They do not measure private model serving, transport, or representative
generation quality. The separate full private FuseFSS decoder passed admission
and entered online evaluation, but was stopped after 99 minutes in measurement
without returning a token. See the [3→1 admission and execution results](../../research/fusefss-sdk-reference.md#shared-public-chunk-source-retry).

BumbleBee selects a public block of up to 256 rows from Qwen's 151,936-row
vocabulary. BFV encrypts the offset within that block. Each embedding is split
into seven 128-feature tiles to fit the existing repacking bounds. The trusted
local harness reconstructs the converted shares and applies the float scale.
The block ID narrows the token to that block; this does not provide full-vocabulary
token privacy.

### Bounded operators in prepared Qwen SDK requests

All seven bounded adaptations also ran through the normal prepared PLLM SDK
path on the same checkpoint and literal four-token prompt.
Each request returned two tokens with the same output-text digest. The benchmark
checks passed: no plaintext prompt or token IDs were sent to providers, no
preparation was requested during generation, and both provider processes
retired cleanly.

The original attention runs in the table below evaluated the encrypted operator
inside the SDK during prefill and cached decode. NEXUS, THOR, and ROSETTA adapt
the first head of layer zero. CacheMir appends to an encrypted K/V slice for two
features of two heads; the fifth append crosses both packing boundaries. The slice
retires with the request and does not enter reusable snapshots. The rest of
attention uses ordinary client arithmetic.

BumbleBee uses BFV lookup and coefficient repacking for all 896 embedding
features during prefill and cached decode. The public embedding table,
selected block, and offset stay inside the SDK client. In this run the lookup
recovered all 4,480 signed INT8 values exactly against the checkpoint table.

Maverick's prepared request keeps the complete layer-zero Q/K/V projection
in the client. It uses the RAA coded evaluator for the grouped W8A8 matrix;
other body projections use prepared workers. FuseFSS runs shared floor
rescale and sign on 32 gated MLP channels in layer zero. Its dealer and both
evaluators run in the client; reconstructed Q12 values go into the ordinary
masked down projection. Both operators run in prefill and cached decode.
The integration tests compare the coded projection with the ordinary local
W8A8 projection and the rescale with an independent floor calculation.

| Adaptation | Request time | First token |
|---|---:|---:|
| [ROSETTA](qwen-sdk-rosetta.json) | 17.82 s | 9.69 s |
| [NEXUS](qwen-sdk-nexus.json) | 29.74 s | 16.94 s |
| [THOR](qwen-sdk-thor.json) | 30.07 s | 18.13 s |
| [CacheMir](qwen-sdk-cachemir.json) | 23.38 s | 12.08 s |
| [BumbleBee](qwen-sdk-bumblebee.json) | 30.45 s | 22.00 s |
| [Maverick](qwen-sdk-maverick.json) | 31.87 s | 17.23 s |
| [FuseFSS](qwen-sdk-fusefss.json) | 21.59 s | 12.24 s |

These single-run times come from the benchmark's request window; they exclude
provider startup and don't establish a speedup or an FP32 quality result.
Use the `he` extra and cached checkpoint to reproduce the raw reports:

```sh
mkdir -p target/paper-examples
for method in rosetta nexus thor cachemir bumblebee maverick fusefss; do
  HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
    uv run --no-sync python "examples/papers/runnable/$method.py" \
    --output "target/paper-examples/$method.json"
done
```

The local Transformers examples that produced the earlier operator reports are
in Git at `b5ea7b8b`, under `examples/papers/runnable/`.

### Process-separated CKKS evaluation

NEXUS, THOR, and CacheMir now send public evaluation material and ciphertexts to
a local provider process over an inherited socket. The SDK keeps the secret key.
The first NEXUS and THOR process runs kept their earlier bounded softmax
schedules; the SDK computed and range-fit scores. For CacheMir the provider owns the encrypted slice from
the first prefill append through cached decode and evaluates attention on that
slice. This is process separation within one trusted host.

| Adaptation | Request time | First token |
|---|---:|---:|
| [NEXUS](qwen-sdk-provider-nexus.json) | 18.86 s | 9.90 s |
| [THOR](qwen-sdk-provider-thor.json) | 21.48 s | 12.44 s |
| [CacheMir](qwen-sdk-provider-cachemir.json) | 13.06 s | 6.97 s |

Each rerun passed the prepared worker privacy checks and matched the prior
four-input, two-output Qwen result. The SDK integration tests also check the
CKKS process boundary, exact cache positions and ciphertext counts across
prefill and decode, and process retirement. The reports' prepared topology
traffic excludes the separate CKKS socket. Single-run timings do not isolate
the effect of moving evaluation to another process.

The [max-shifted NEXUS rerun](qwen-sdk-nexus-max-shift.json) replaces score
compression with a row-max shift and a floor at −16. The provider evaluates
the 256th-power exponential and reciprocal, with padding contributing zero.
The SDK still computes the scores and their maximum. The first head of layer
zero covered prefill and cached decode; the output digest matched the previous
run. The request took 18.25 s (9.93 s to first token). A focused numerical test
checks narrow and wide logit spreads and a full eight-score row against clear
softmax within `0.001`. The SDK separately checks the encrypted result against
the repeated-squaring approximation within `0.0002` per probability.

#### THOR upper-diagonal contractions in live Qwen attention

The [Qwen diagonal benchmark](qwen-thor-diagonal-attention.json) packs eight
upper diagonals in CKKS to compute the score matrix and the weighted value
reduction for one full 64-feature head in layer zero. A separate local process
evaluates both products during four-token prefill and cached decode. The client
packs post-RoPE Q/K and decrypts scores at the softmax boundary; it then encrypts
the exact causal weights with V. The returned context replaces that head's FP32
output. Q/K/V projections, softmax and K/V cache remain client-side. There is no
bootstrap or end-to-end encrypted THOR attention block in this experiment.

Both generated IDs matched FP32. Across both phases, 128 score lanes and 1,024
context lanes (including padding) matched the dense references within `0.000248`
and `0.00000060`, respectively. Each phase used 11 rotations, two ciphertext
products, and two rescales. The run used 66.60 MB of framed traffic, including
59.22 MB of setup, and took 0.60 s to first token including setup and checks.

```sh
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run --no-sync python -m examples.benchmarks.qwen_thor_diagonal_attention \
  --output target/qwen-thor-diagonal-attention.json
```

The [encrypted-chain rerun](qwen-thor-encrypted-attention.json) keeps diagonal
scores, causal weights and weighted V in one CKKS evaluator. The client shifts
K by its first row, which shifts every score in a query row by the same amount
without changing its spread. The evaluator squares a degree-13 adaptation of
THOR's half-exponential, then normalizes once using a bounded reciprocal. This
cancels the first normalization algebraically rather than reproducing THOR's
two approximate normalization passes. The client decrypts only the context.

All 320 context values were checked, and both generated IDs matched FP32; the
first generated ID fed cached decode. Max approximation error versus FP32 was
`0.000000904`; max CKKS error against the clear recipe was `0.0000210`. Each
phase used 24 ciphertext products, 28 rotations and 14 serial rescale levels.
Setup took 4.39 s and accounted for 511.98 MB of the 560.25 MB framed traffic.
First token took 6.30 s including setup and checks. Provider inputs are public
evaluation material and ciphertexts with fixed geometry. Projections, K/V
storage and token selection stay client-side; no refresh or BERT run was tested.

```sh
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run --no-sync python -m examples.benchmarks.qwen_thor_diagonal_attention \
  --encrypted-softmax --output target/qwen-thor-encrypted-attention.json
```

#### NEXUS repeated-squaring attention in live Qwen

The [NEXUS rerun](qwen-nexus-encrypted-attention.json) uses the same bounded
encrypted score-to-context path for one full layer-zero head. It replaces
THOR's polynomial with eight squarings of a masked `(1 + score / 256)` base,
followed by a three-step reciprocal. A shared first-key shift preserves the
score spread. The clear harness checks the score and denominator ranges; the
evaluator never opens scores or weights. The client decrypts the context and
combines identical periodic tiles by median to reduce decoding noise.

Three fresh-key runs matched both FP32 token IDs with real token feedback and
checked all 320 context values per run. Maximum approximation error versus FP32
was `0.00006853`; maximum CKKS error against the independent clear recipe was
`0.00000520`. Each phase used 15 ciphertext products and 28 rotations. Framed
traffic was 560.25 MB (511.98 MB setup); first token took 6.41–7.78 s including
setup and checks. Projections, K/V storage and selection remain client-side.
This tests a bounded Qwen adaptation without refresh or encrypted BERT argmax.

```sh
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run --no-sync python -m examples.benchmarks.qwen_thor_diagonal_attention \
  --nexus-softmax --output target/qwen-nexus-encrypted-attention.json
```

A matched local control exercised both recipes through the shared CKKS
weighted-value contraction. Each checked 320 generated context values against
independent dense and recipe-specific oracles: four prefill rows and one
decode row, at 64 features per row. The evaluator had no decryption key.

| Recipe | Ciphertext products | Relinearizations | Rescales | Rotations | Ciphertext additions |
|---|---:|---:|---:|---:|---:|
| THOR | 24 | 24 | 38 | 28 | 40 |
| NEXUS | 15 | 15 | 16 | 28 | 28 |

Counts are per phase. Both generated controls passed. The fresh trained
rerun did not launch: 13.265 GiB was available against the 24 GiB launch floor.
The trained timing, traffic, and feedback results above are historical.

```sh
uv run --no-sync pytest -q tests/test_encrypted_state_and_lookup.py \
  -k 'diagonal_chain and (thor or nexus)'
```

#### Full CacheMir GQA group across both packing boundaries

The [Qwen cache benchmark](qwen-cachemir-gqa.json) uses all seven query heads
and 64 features of one layer-zero GQA group. One process retains the encrypted
K/V across every prefill row and cached decode. Decode adds token nine, taking
K from four to five ciphertexts and V from four to eight. The provider computes
encrypted dot scores and weighted V reads; the trusted client decrypts scores,
normalizes with exact softmax, and encrypts the weights. K/V never returns to
the client over the evaluator socket.

Both generated IDs matched the FP32 control. Across 1,260 decoded score lanes
and 16,128 decoded value lanes, maximum score error was `0.00112` and maximum
attention error versus FP32 was `0.00000305`. The run used 39.06 MB of framed
traffic, including 13.25 MB of setup, and took 0.56 s to the first token with
setup and the numerical checks included. This is a local Transformers
benchmark; it does not measure the prepared SDK, encrypted normalization,
encrypted projection, or ciphertext refresh.

```sh
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  uv run --no-sync python examples/benchmarks/qwen_cachemir_gqa.py \
  --output target/qwen-cachemir-gqa.json
```

#### Resident encrypted K/V through encrypted normalization

The [resident attention run](qwen-cachemir-resident-attention.json) closes
the score-to-context path for one layer-zero Qwen head. The evaluator holds
encrypted K/V and the broadcast first-key anchor. At decode it adds only the
new K/V row to the cached ciphertexts, then runs diagonal scores, bounded
polynomial softmax and the value contraction. The client decrypts only the
context and feeds the selected token back into Qwen.

Both token IDs matched FP32 across four prefill rows and one cached decode.
Across 320 context values, maximum CKKS error against the clear recipe was
`0.00000665`; maximum recipe error versus FP32 was `0.000000904`. Both
cached ciphertexts retained all 14 usable rescale levels after each read.
First token took 8.51 s including setup and numerical checks. Traffic totaled 568.12 MB,
including 511.98 MB of setup. Decode still sends two full-width ciphertexts;
the sparse update saves retransmitting old values, with no wire-byte saving
at this packing size. This experiment starts with client-side projections
and uses a fixed two-phase diagonal layout without bootstrapping.

```sh
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run --no-sync python -m examples.benchmarks.qwen_thor_diagonal_attention \
  --resident-cache --output target/qwen-cachemir-resident-attention.json
```

### BumbleBee packed projection and BFV-to-share conversion

The [Qwen projection benchmark](qwen-bumblebee-linear.json) replaced the full
896×896 layer-zero query projection during four-token prefill and one
cached-decode step. A separate process received public W8 weights and BFV
evaluation material, multiplied the encrypted A8 rows, and subtracted a fresh
mask across every slot. It returned ciphertexts encoding the client share; a
separate test-oracle link carried the provider share. The trusted harness
reconstructed and dequantized the result before attention. All 4,480 signed
dot products matched exactly, and both generated tokens matched the FP32
control. Maximum FP32 projection difference from quantization was `0.05792`.

Operator time was 0.99 s for prefill and 0.98 s for decode, with 4.34 MB of
one-time public setup. The experiment reconstructs at the projection boundary;
the rest of attention does not run on shares.

```sh
uv run python examples/benchmarks/qwen_bumblebee_linear.py --output target/qwen-bumblebee-linear.json
```

The [shared RoPE run](qwen-bumblebee-shared-rope.json) keeps the query
projection split through the public rotary transform. Each party applies the
same fixed-point transform to its own share. The harness opens the rotated
query, adds the public rotated bias and feeds it into attention; the first
selected token feeds cached decode. All 4,480 rotated residues matched an
independent integer oracle, and both selected tokens matched FP32. Maximum
error was `0.03677` versus W8A8 with exact RoPE and `0.05788` versus FP32.
This covers tiled slot BFV; coefficient OLT and circuit privacy remain open.

```sh
uv run python examples/benchmarks/qwen_bumblebee_linear.py \
  --shared-rope --output target/qwen-bumblebee-shared-rope.json
```

### Seeded GKM on the matched WAN request

The [three-arm SDK report](qwen-sdk-wan/gkm-transport.json) uses Paper 1's Qwen
4+2 workload, staged public weights, and simulated 100 Mbps down / 40 Mbps up
per party with 30 ms RTT. Two fresh processes per arm produced identical
commitments for every selection's logits, active KV, history, position and
token, released only after whole-response verification.

| Transport | Request TCP stream traffic, median | Full request, median (range) |
| --- | ---: | ---: |
| Full shares, scalar schedule | 87.73 MB | 124.29 s (124.288–124.291) |
| Seeded shares, ring64 batches | 79.78 MB | 93.45 s (90.54–96.36) |
| Seeded shares, exact-width batches | 70.57 MB | 92.39 s (90.62–94.17) |

The seeded arms are comparable under the benchmark contract; packing removes
11.5% of stream bytes in both pairs. The full-share arm uses a different
schedule and does not assume seeded sharing, so its results are descriptive.
All arms charge fresh verification publication and run on CPU. See the
[SDK command](../../../examples/papers/runnable/README.md#compare-gkm-transport-choices).

### Eight-token verified GKM request

The [Qwen SDK run](qwen-sdk-gkm-eight.json) accepted all eight tokens from a
30-token rendered prompt. Both workers completed the seven cached-decode
steps. All eight tokens became available together after verification, 138.54 s
after request start. The cold measurement took 151.65 s. The runtime audit
recorded zero plaintext prompt bytes and zero plaintext token IDs sent to
workers, with 355.74 MB of covered application bodies across the two worker
links. The benchmark did not capture TCP stream byte counts.

```sh
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run --no-sync python examples/papers/runnable/gkm.py \
  --output target/qwen-sdk-gkm-eight.json --output-tokens 8
```

### Replicated PUMA causal attention

The [Qwen attention benchmark](qwen-puma-softmax.json) runs one layer-zero
head over causal widths 1–5, covering four-token prefill and cached decode.
Three replicated-share Q18 executors compute the maximum, clipped exponential,
reciprocal, and weighted V sum. Each party passes its own softmax share directly
into the matrix product. The trusted harness checks the resulting 320 context
words against signed integer dot products with one stochastic truncation per
word. It inserts the reconstructed context into the decoder; both generated
IDs match the FP32 control.

Maximum Q18 softmax error against the floating counterpart of the PUMA recipe
was `0.0000162`. The recipe itself differed from exact softmax by up to
`0.00627`, and the maximum context difference versus FP32 was `0.000584`.
The five rows used 468 native exchange rounds and 173,252 bytes of encoded
peer frames. The probe hosts all three roles in one trusted subprocess and
accepts clear scores and V from the harness. Scores, projections, and K/V
storage remain in the harness; setup traffic and real network transport are
outside the frame counts. This does not change trained PUMA decoder admission.

The [three-process rerun](qwen-puma-softmax-process.json) sent each evaluator
only its adjacent score and V shares, with setup and evaluation traffic going
directly over pairwise Unix sockets. The 320 context words passed the same
integer check, and both generated IDs matched FP32. The 468 native rounds and
173,252 native evaluation bytes matched the in-process schedule. Framed peer
traffic including setup and barriers was 200,600 bytes; client requests and
replies added 64,470 bytes, for 265,070 bytes across the role links. These counts
exclude the trusted benchmark harness's own input pipe. This is a same-host,
honest-role experiment; scoring, K/V storage, and token selection remain in
the trusted harness.

The [shared-score run](qwen-puma-qkv.json) moves the score product to the same
three evaluators. Each gets adjacent shares of scaled Q, transposed K, and V.
One replicated-share session per row carries the scores into causal softmax
and the weights into the V product without opening either intermediate at a
role. The trusted harness receives final context shares and a copy of the
weight shares for its numerical check; it never receives score shares. Fixed
public operand norms (16 for scaled Q, 256 for K) bound the complete score
dot product before one Q18 truncation. The harness checks those bounds before
sharing; the evaluators do not learn the observed norms.

Both Qwen tokens matched FP32, and all 320 context words passed the integer
check. The Q18 softmax differed from the clear recipe by at most `0.0000201`;
the recipe differed from exact softmax by `0.00627`. Context differed from
FP32 by at most `0.000581`. Scoring added three native rounds per row, for
483 total. Framed peer traffic was 204,440 bytes including setup and
barriers; client requests and replies added 125,190 bytes, for 329,630 bytes
across role links. This covers one head of layer zero. Projection, K/V storage
and token selection stay with the trusted harness.

The [resident-cache run](qwen-puma-resident-cache.json) retains that head's
replicated K/V in the same three evaluator processes through prefill and
cached decode. Each process receives one new K/V share pair per position and
public projection weights once. It reads its local prefix and applies the
public output projection to its context shares. The harness reconstructs
the Q36 projection contribution for Qwen and the softmax weights for the
integer check. Unprojected context does not cross the evaluator boundary.
The harness keeps independent clear K/V for its reference and selects the
feedback token.

Both tokens matched FP32. All 4,480 projection values passed the integer
rounding interval check; maximum projection error versus FP32 was `0.000185`.
The run used 483 native peer rounds and 1,844,126 role-link bytes, including
1,376,256 bytes of public projection setup. In the paired run without resident
K/V or protected projection, the same 483 rounds used 329,630 bytes.
Resident K/V saved 61,440 bytes of client uploads before weight setup;
returning 896 projection shares per role instead of 64 context shares
increased replies by 199,680 bytes. This is one protected head with a
five-position window; normalization, embedding and token selection remain
outside the shared path.

The [resident-cache residual run](qwen-puma-resident-residual.json) extends the
same Qwen head through the attention residual add. The trusted harness shares
the residual plus the other heads' FP32 projection contribution; each evaluator
adds its adjacent shares to its protected Q36 projection. Qwen consumes the
reconstructed updated hidden state at post-attention RMSNorm. Only the trusted
oracle reconstructs the probability weights. No evaluator receives plaintext
prompts, token IDs, K/V, or residuals.

All 4,480 updated hidden-state values passed the integer rounding interval
check. Maximum error versus the clear FP32-path reference was `0.000185`;
both generated tokens matched FP32. The add used no extra peer rounds
(483 total). Relative to the resident-cache projection probe, it added
215,040 bytes of client uploads and kept replies unchanged, for 2,059,166
total role-link bytes.

The [resident RMSNorm run](qwen-puma-resident-rmsnorm.json) keeps the Q36
attention residual in the evaluator roles and uses Q18 truncation and the
source-order RMSNorm over all 896 hidden coordinates. The trusted harness opens
the normalized result for Qwen's clear MLP, then shares the MLP output for the
evaluators to add to the retained residual. Only that block output returns to
Qwen for the next layer; softmax weights still return to the trusted oracle.

All three fresh-share runs passed 4,480 Q18 normalization and 4,480 Q36
block-output interval checks each. Both tokens matched FP32 in each run, with
the first selected token driving cached decode. Maximum RMSNorm error against
the clear PUMA recipe was `0.02735`; maximum clear-recipe error against exact
RMSNorm was `0.04203`; maximum block-output error against Qwen FP32 was
`0.06695`. The run used 813 peer rounds and 3,985,052 role-link bytes,
including 21,504 bytes to distribute the public RMSNorm gain. The final
residual add used no peer rounds. First token took 0.166–0.435 seconds
including the oracle, compared with 0.143 seconds in the paired residual-only
run. This covers one protected head feeding full-width normalization. The MLP,
other heads, embeddings and token selection remain in the trusted harness;
trained decoder admission and whole-block truncation qualification are unchanged.

The [shared-softmax run](qwen-puma-shared-softmax.json) uses the same schedule
without returning any probability shares. The trusted oracle bounds the value
sum from quantized Q/K/V and the PUMA equations, then checks normalization and
the block output. Across three fresh-share runs, both tokens matched FP32 and
all 4,480 Q18 normalization and 4,480 Q36 block-output checks passed per run.
The widest softmax bound spanned 66 Q18 words. The run used the same 813 peer
rounds and saved 720 reply bytes versus the audit run, for 3,984,332 total
role-link bytes. First token took 0.174–0.592 seconds including the oracle,
versus 0.163 seconds in the paired audit run.

```sh
mkdir -p target
build_dir=$(mktemp -d "$PWD/target/puma-softmax.XXXXXXXX")
CARGO_TARGET_DIR="$build_dir" cargo build --locked --offline -j 1 --release \
  -p pllm-core --example puma_softmax_probe
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run --no-sync python -m examples.benchmarks.qwen_puma_softmax \
  --processes \
  --probe "$build_dir/release/examples/puma_softmax_probe" \
  --output target/qwen-puma-softmax.json
```

For the shared-score run, add `--shared-scores` and use
`--output target/qwen-puma-qkv.json`. For resident K/V and shared projection,
add both `--shared-scores --resident-cache` and use
`--output target/qwen-puma-resident-cache.json`.
For the residual handoff add `--residual-add` to that command and write
`--output target/qwen-puma-resident-residual.json`.
For the shared normalization run add `--rmsnorm` to the residual handoff
command and write `--output target/qwen-puma-resident-rmsnorm.json`.
To keep probabilities shared, also add `--keep-softmax-shared` and write
`--output target/qwen-puma-shared-softmax.json`.

### Maverick coded projection in a separate process

The [Qwen SDK run](qwen-sdk-provider-maverick.json) delegates the complete
layer-zero W8A8 Q/K/V projection during prefill and cached decode. The local
evaluator receives public weights and masked field elements over an inherited
socket. The SDK retains the masks, verifies every returned row with fresh
independent checks, and only then supplies the projection to the decoder.
Tests compare the full and partial batches against exact integer products and
reject a modified final claim.

The four-token prompt produced the same two output tokens as the earlier SDK
run, and the prepared-worker audit passed. Request time was 11.07 s, with
5.52 s from online start to first token. Prepared-topology traffic excludes the
evaluator socket. This run uses the uncertified BabyBear reference on one
trusted host; it does not qualify the paper's field or joint batch verifier.

The [Protocol 2 tile replay](qwen-maverick-protocol2.json) uses two independent
64×64 Q8 query-projection tiles from Qwen layers zero and one. The client fixes
all four original replies (two layers across prefill and cached decode) before
sampling the primary challenges, then checks both auxiliary replies before
releasing any tile results. All 256 field outputs matched independent dots, and
altering either a late original or a late auxiliary reply withheld all results.
Setup derived 2.62 MB of public matrices; a successful verification used 5,088
logical payload bytes and took 1.36 ms after setup. FP32 drives generation in
this replay. The bounded capsule runs in one process and does not certify its
codes or qualify model-wide verification.

```sh
build_dir=$(mktemp -d "$PWD/target/maverick-protocol2.XXXXXXXX")
CARGO_TARGET_DIR="$build_dir" cargo build --locked --offline -j 1 --release \
  -p pllm-core --example maverick_protocol2_probe
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run --no-sync python -m examples.benchmarks.qwen_maverick_protocol2 \
  --probe "$build_dir/release/examples/maverick_protocol2_probe" \
  --output target/qwen-maverick-protocol2.json
```

Add `--model Qwen/Qwen3-4B` to replay the same tile geometry on Maverick's
source-anchor model. It requires the complete local checkpoint at
`1cfa9a7208912126459214e8b04321603b3df60c`, including all three weight shards.
The Qwen3 path was checked with a generated checkpoint; the trained 4B run
stopped before execution because the three local shards were missing.

Add `--live` and choose a new output path to feed accepted results into Qwen
attention. The [live Qwen 0.5B run](qwen-maverick-protocol2-live.json) delegates
the 64×64 Q8 tile of both layer-zero Q and K. All 640 live outputs and 128
padding outputs matched the integer oracle. The real prefill token drove cached
decode, and both selected IDs matched FP32. Changed original and auxiliary
replies were rejected in separate checks for every batch. Each batch charged
2.62 MB of publication and 5,088 bytes of logical verifier traffic. The
remaining projections run locally in FP32, and each batch uses a fresh
same-process reference with uncertified codes.

### FuseFSS protected SiLU on Qwen

This operator benchmark captures all 14,592 layer-zero gate-projection values
for the three-token Qwen prompt `user: hi`. It quantizes that FP32 projection
to Q12, runs the native protected SiLU gate in tensor wavefronts, and checks
every reconstructed word against an independent fixed-point oracle.

The local coordinator runs both workers serially and measures dealer
issuance/export, worker import, peer-frame handling and byte counts. It
exchanges packets and frames in-process, so the timings exclude socket and
peer wait. The benchmark does not measure a full MLP or decoder request.

In the [paired release-mode run](qwen-fusefss-silu.json), all 14,592 Q12
results matched exactly in each of four samples per build on Apple M5.
The earlier full-scan contraction removed the one-hot buffer but showed no
speedup. The faster variant also skips DCF subtrees whose table differences
are all zero. For this SiLU table, 438 of 1,024 cyclic coefficient differences
are nonzero. Across all masked openings, the variant expands at most 548
internal nodes per SiLU lookup, down from 1,023. The atomic token one-hot
path still traverses its full domain. Dealer material and peer-frame formats,
one-use ownership, and conservative work and allocation quotes are unchanged.

| Median per layer | Full scan | Sparse contraction |
|---|---:|---:|
| Local elapsed time | 11.79 s | 8.31 s |
| Native process CPU time | 11.08 s | 8.03 s |
| Both workers advancing peer frames | 5.98 s | 3.21 s |

Each sample still exported 244,912,128 dealer packet bytes and exchanged
35,284,472 peer-frame bytes across 755 local wavefront exchanges. The existing
chunked interval lookup would use four DCF keys and 1,030 point evaluations per
1,024-entry lookup. Even coalescing equal adjacent coefficients into one
interval table leaves 439 point evaluations of depth ten. These are operation
counts, not measured timings. The sparse experiment does not establish
full-decoder latency or a completed private request.

With the pinned checkpoint cached and the `quality` extra installed:

```sh
mkdir -p target
build_dir=$(mktemp -d "$PWD/target/fusefss-silu.XXXXXXXX")
CARGO_TARGET_DIR="$build_dir" cargo build --locked --offline -j 1 --release \
  -p pllm-garble --example fusefss_silu
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 \
  uv run --no-sync python -m examples.benchmarks.qwen_fusefss_silu \
  "$build_dir/release/examples/fusefss_silu" --samples 4
```

To reproduce the comparison, build the same example at `90dcce19` for the
full-scan baseline. Pass both release executables with distinct names. The
driver uses the same activations for both and reverses the order every other
sample.

#### Two evaluator processes during generation

The [process-separated run](qwen-fusefss-silu-process.json) replaces layer-zero
SiLU across all 4,864 channels in the local Qwen decoder. Two evaluator
processes receive one input share and fresh dealer material each, exchange
peer frames directly, and return output shares. The trusted client is the
dealer and reconstructs the result for the rest of the decoder. The first
generated token feeds back into cached decode. In each of three release runs,
all 19,456 Q12 outputs matched the independent oracle and both generated
tokens matched the FP32 control. Maximum SiLU approximation error was `0.007753`.

| Per phase | Prefill (3 tokens) | Decode (1 token) |
|---|---:|---:|
| Median operator wall time, including dealer and process startup/exit | 3.96 s | 1.36 s |
| Dealer material across both links | 255.42 MB | 85.14 MB |
| Peer frames across both directions | 35.29 MB | 11.76 MB |
| Peer exchanges | 755 | 256 |

The processes run on the same trusted host. Output shares are reconstructed at
the SiLU boundary, so this does not establish a full private decoder. Reuse the
release build above and run:

```sh
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  uv run --no-sync python -m examples.benchmarks.qwen_fusefss_silu \
  "$build_dir/release/examples/fusefss_silu" --process-workers --samples 3
```

#### Full-width FuseFSS gated SiLU through public down projection

The [paired Qwen run](qwen-fusefss-gated-projection.json) keeps all 4,864
layer-zero SiLU results shared through the gate/up multiply, signed Q24→Q12
floor, and public Q12 down projection. Each evaluator accumulates its own
projected shares; the trusted client receives only the final 896 Q24 values per
row after combining those shares. The client computes the original gate/up
projections and issues fresh dealer material for each tensor chunk.

Both rescale schedules matched all 3,584 Q24 oracle outputs in each of two
samples and produced the same two tokens as FP32, with actual cached feedback.
Maximum projection error versus FP32 was `0.008042`. Joined arithmetic right
shift used 1,136 peer exchanges across prefill and decode, versus 1,192 for
separate truncation and sign extension. Total traffic increased from 612.12 MB
to 613.83 MB including setup and dealer material. End-to-end benchmark times
overlapped (6.36–6.76 s joined; 6.44–6.45 s split), so this run shows fewer
rounds without a demonstrated wall-time gain. It covers one MLP layer in a
same-host reference, with the rest of decoding in the trusted harness.

The [Paper 1 prompt rerun](qwen-fusefss-gated-projection-4x2.json) uses `The quick
brown fox` and two selections. In both pairs, joined rescale cuts peer
exchanges from 1,490 to 1,420 while all-role frame bytes increase from 730.29 to
732.43 MB, including dealer material and public setup. All 4,480 Q24
values per run match the independent integer oracle; both tokens match FP32.
Times include the local FP32 decoder and oracle checks.

```sh
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run --no-sync python -m examples.benchmarks.qwen_fusefss_gated_projection \
  --probe "$build_dir/release/examples/fusefss_silu" --paper-prompt \
  --output target/qwen-fusefss-gated-projection-4x2.json --samples 2
```

#### FuseFSS shared softmax through the value sum

The [Qwen attention run](qwen-fusefss-attention.json) combines protected max,
negative exponential, denominator, reciprocal, and weighted value accumulation
in one program. Two evaluator processes receive one score/value share each and
return only Q24 context shares. Neither evaluator opens the softmax weights.

For one layer-zero head, all 320 context values matched an independent Q24
oracle across four prefill rows and one cached decode row. Both generated token
IDs matched FP32, with maximum context error `0.000869`. The run used 126 peer
rounds and 1,099,482 bytes across role links, including 816,992 bytes of dealer
packets. The trusted harness computes Q·K, issues fresh material, and runs the
remaining model operations. The same-host evaluator pair restarts per row.

The [split-circuit run](qwen-fusefss-attention-split.json) keeps the same math
and bounds. Each evaluator passes its own probability share into a separate
value-sum circuit without sending it back to the harness. Four runs of each
schedule, in balanced order, all matched the 320 Q24 outputs and both FP32
token IDs. Both schedules used 1,215 dealer material steps, 126 rounds, and
1,099,482 all-link bytes. Median time to first token (including the oracle)
was 177 ms combined and 184 ms split; median two-token generation was 247 ms
and 255 ms, respectively. This comparison isolates the circuit boundary;
the two schedules use the same cryptographic gates and source tables.

Reuse the `fusefss_silu` build above:

```sh
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run --no-sync python -m examples.benchmarks.qwen_fusefss_attention \
  --probe "$build_dir/release/examples/fusefss_silu" \
  --output target/qwen-fusefss-attention.json
```

Add `--split` and choose a separate `--output` path to run the split schedule.

### SIGMA masked gated SiLU into public down projection

The [full-width Qwen run](qwen-sigma-masked-projection-full.json)
keeps the Q12 `SiLU(gate) × up` output masked as it goes into the
public-weight down projection. Two evaluators receive masked gate/up inputs
and one-use material from the trusted client/dealer. They evaluate the gate,
project the masked result, and subtract a dealer correction that both removes
the old mask and adds a fresh output mask. Each evaluator sums the masked
projections of all 19 tiles and returns one masked Q24 row. The client releases
the projection after both frames match. No gated activation, prompt, or token
ID is sent in plaintext to either evaluator.

This replaces the entire 4,864-channel layer-zero gated activation and down
projection to 896 hidden dimensions, extending the [32-channel run](qwen-sigma-masked-projection.json).
The trusted decoder feeds the first generated token back through cached decode.
Both tokens matched FP32. This same-host run assumes non-colluding evaluators;
the gate/up projections, residual, normalization, and softmax still run in
the trusted harness.

| Per phase | Prefill (3 tokens) | Decode (1 token) |
|---|---:|---:|
| Q24 outputs matching independent integer oracle | 2,688 | 896 |
| Maximum absolute error vs. FP32 projection | 0.008964 | 0.007140 |
| Peer exchanges | 627 | 209 |
| All-link bytes, including public weight setup | 86,865,412 | 75,442,076 |
| Operator wall time, including setup and dealer | 0.583 s | 0.274 s |

With the cached checkpoint and `quality` extra:

```sh
mkdir -p target
build_dir=$(mktemp -d "$PWD/target/sigma-projection.XXXXXXXX")
CARGO_TARGET_DIR="$build_dir" cargo build --locked --offline -j 1 --release \
  -p pllm-garble --example masked_projection_probe
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run --no-sync python -m examples.benchmarks.qwen_sigma_masked_projection \
  --probe "$build_dir/release/examples/masked_projection_probe" \
  --output target/qwen-sigma-masked-projection-full.json
```

#### Full-width SIGMA through the residual add

The [masked residual run](qwen-sigma-masked-residual.json) carries all 896
projected coordinates into the layer-zero MLP residual add. The client/dealer
supplies a re-masked residual, and the evaluators return only the masked sum.
The client opens the updated hidden state after both evaluator replies agree;
it does not open the gated activation or the standalone down projection.

All 3,584 Q24 residual outputs matched the integer oracle. Maximum absolute
error versus FP32 was `0.008964` in prefill and `0.007140` in cached decode;
both selected token IDs matched FP32. The residual frames added 57,920 bytes
without adding evaluator-to-evaluator exchanges. The whole run used 162.37 MB
across all links, including public weights, with 2.47 s generation time
including the validation oracle. Normalization and the rest of the decoder
remain in the trusted harness. Reuse the probe above:

```sh
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  uv run --no-sync python -m examples.benchmarks.qwen_sigma_masked_projection \
  --probe "$build_dir/release/examples/masked_projection_probe" --masked-residual \
  --output target/qwen-sigma-masked-residual.json
```

The native `public_projection::residual_floor` handoff extends this boundary
by one operation: the evaluator passes its masked Q24 sum directly to
SIGMA GapARS, yielding a masked Q12 row in the 50-bit ring required by the
normalization reference. The evaluator never widens the masked 40-bit word
directly. Issuance checks the combined projection and residual bound and
samples full-width output masks. This is a local reference with synthetic
regression coverage. Process transport and inverse-square-root normalization
remain open; the Qwen report above still ends at the Q24 residual sum.

### Encrypted cache and affine lookup

These local operator runs use the existing `he` extra. CacheMir's fifth append
increases the retained K tiles from two to three and the V ciphertexts from
two to four. It derives both heads' attention over all five tokens without
decrypting cached state, and compares every CKKS slot with a dense oracle.
The run uses a bounded approximate softmax and no refresh.

The ROSETTA run constructs every affine candidate from encrypted slope,
coordinate and intercept, then applies four encrypted conditional rotations
to that accumulator. The result stays encrypted until the client checks it.
It uses BFV SIMD rotations in place of TFHE blind rotation and omits CKKS
conversion and HomComp. Both experiments use generated inputs and measure
local operators only.

The [encrypted denominator follow-up](rosetta-encrypted-denominator.json)
encrypts the denominator bits instead of computing a cell index in plaintext.
BFV comparisons against public midpoints select one of 64 quantized points on
the same four-segment affine table. All 23 boundary cases and 16,361 masked
slots matched the fixed-point oracle; maximum absolute error against the true
reciprocal was `0.03031` (rounded up). The
[Qwen SDK run](qwen-sdk-rosetta-encrypted-input.json) used this selection in
prefill and cached decode, matched the original two-token output digest, and
passed the no-plaintext-prompt and no-plaintext-token-ID checks. It took
12.39 s for the request window. BFV still runs inside the client SDK and starts
from bits of a client-computed denominator; there is no CKKS-to-TFHE switch.

```sh
uv run --no-sync python -m examples.benchmarks.encrypted_interleaved_cache \
  --output target/cachemir-encrypted-interleaved-cache.json
uv run --no-sync python -m examples.benchmarks.encrypted_affine_lookup \
  --output target/rosetta-encrypted-affine-lookup.json
uv run --no-sync python -m examples.benchmarks.encrypted_affine_lookup \
  --encrypted-denominator --output target/rosetta-encrypted-denominator.json
```

### PUMA-inspired clipped softmax on prepared PLLM

On 4 December, both arms of the [ordinary benchmark report](puma-prepared-smollm2.json)
completed one cold greedy request with **32 input tokens and two output tokens**
on pinned SmolLM2-135M-Instruct, native CPU and Apple M5 loopback. Both used the
same prepared W8A8 runtime. The candidate changes the local attention softmax
only: subtract the row maximum and `1e-6`, zero entries below `-14` (including
causal masks), approximate the surviving weights as `(1 + x/32)^32` using five
squares, then normalize with an FP32 reciprocal. Prompt text, token IDs and
plaintext attention stay client-side; privacy relies on non-colluding
preparation and inference roles with one-use material. This experiment neither
uses PUMA's three-party protocol nor protects public model weights.

| Metric | Prepared control | Clipped softmax |
|---|---:|---:|
| Request setup through completion | 8.799 s | 8.722 s |
| Online time to first token | 5.224 s | 5.147 s |
| Request time per generated token (two outputs) | 4.400 s | 4.361 s |
| Covered application-body bytes (setup through scenario) | 86,861,191 | 86,861,191 |
| Client process peak RSS | 218.8 MiB | 218.7 MiB |

Both runs passed token counts, no plaintext prompt or token IDs on the wire,
no online preparation and memory checks, with zero observed swap growth.
The greedy output-text digests differ. The candidate was about 0.08 s faster in
this pair and about 0.14 s slower in an earlier smoke pair. This demonstrates
end-to-end execution; the timings do not establish a speedup. The experiment
does not measure broader quality, TCP stream bytes or comparative serving rank.

With the pinned checkpoint cached locally and the project wheel installed:

```sh
HF_HUB_OFFLINE=1 uv run --no-sync python -m examples.papers.puma_prepared \
  --output target/puma-prepared-smollm2.json
```

The same 32+2 comparison on pinned Qwen2.5-0.5B-Instruct used `hello world!`
to match the input token count under Qwen's chat template. Both arms passed
the benchmark checks and produced identical greedy output-text digests.

| Metric | Prepared control | Clipped softmax |
|---|---:|---:|
| Request setup through completion | 8.206 s | 8.109 s |
| Online time to first token | 4.887 s | 4.797 s |
| Covered application-body bytes | 258,547,368 | 258,547,368 |
| Client process peak RSS | 493.0 MiB | 497.5 MiB |

The [Qwen report](puma-prepared-qwen-0.5b.json) contains one cold sample per
arm. Use `--model qwen` in the command above and choose a separate output path.

### Trained workload decision for replicated PUMA

The executed GKM 4+2 response took 143.873 s (one historical cold sample),
including 87,227,888 covered application-body bytes across setup, online and
teardown. Client/worker A/worker B peak RSS was 1.78/1.68/1.68 GiB. These
measurements belong to that report's build and tokenization. No PUMA response
was accepted on that workload; throughput, quality, RSS and traffic for that
cell are **unmeasured**.

The [later canonical GKM recipe](../../../examples/papers/README.md#gkm-canonical-measurement--2026-11-10)
recorded 108.985 s for one cold request with **30 actual input tokens and two
outputs**, within the 32+2 budget. Its raw report was not distributed. Different
builds, token counts and reports preclude pooling those two GKM timings.

The config-only screen below used the ordinary runtime estimator on local
revisions `7ae557604adf67be50417f59c2c2f167def9a775` (Qwen2.5-0.5B-Instruct)
and `12fd25f77366fa6b3b4b768ec3050bf629380bac` (SmolLM2-135M-Instruct).
Numbers are estimated host bytes, excluding an independent oracle. Lengths are
capacities, not observed token counts.

| Checkpoint | Input + output | GKM | Public-weight PUMA |
|---|---:|---:|---:|
| Qwen | 4+2 | 9,548,961,600 | 2,601,779,200 |
| Qwen | 32+2 | 9,578,657,520 | Refused: 2,160,340 public lookup operations; limit 1,048,576 |
| SmolLM2 | 4+2 | 5,046,004,900 | 2,601,779,200 |
| SmolLM2 | 32+2 | 5,055,790,420 | 2,601,779,200 |

The PUMA estimate alone would give the wrong go/no-go decision. Historical
Qwen 4+2 attempts using trie lookup refused at layer-six RMSNorm before worker
launch; the compact publisher also has separate construction limits
([capacity and numerical evidence](../../../paper/methods/puma-feasibility.md)).
For SmolLM2, the full cached snapshot included an unsupported training report.
On 3 December we used a separate inventory containing only the eight model and
tokenizer files from the same pinned upstream revision. All eight matched upstream;
the original cache and source admission rules were unchanged. Replicated source
admission passed, and the admitted tokenizer rendered `hello` to exactly 32 tokens.
The ordinary cold benchmark refused at **host launch**: 13,409,878,016 bytes
(12.489 GiB) available against 24 GiB required. No worker started, so whole-program
numerical admission, token selection, latency and quality remain unknown. This
is a host constraint, not an estimate of SmolLM2's memory requirement. Neither
checkpoint supplies a matched serving pair.

On a subsequent metadata-only screen of that pinned SmolLM2 request, the SDK
estimated **1.94 GiB before margin, 2.42 GiB with its 25% margin** (801.25 MiB
client and 560 MiB per worker after margin). The 269,060,552-byte checkpoint
passed source admission. The disk check required 7.51 GiB including reserve,
with 84.75 GiB free on the home volume. Both RAM and disk estimates passed.
The separate launch-policy sample found 11.46 GiB available under normal
pressure, **12.54 GiB short** of the 24 GiB floor. That shortfall varies with
host load. PUMA prices execution with a fixed 192 MiB allowance per role;
file sizes scale with the model, but the RAM estimate does not measure tensor
residency or allocator peaks.

The current SmolLM2 recipe replaces the historical fixed 24 GiB launch floor
with the **source-bound native request estimate including margin** (2.42 GiB).
During execution it uses the estimator's runtime floor (496.25 MiB on this
host). One guarded 32+2 attempt passed memory admission, then reported
`target_execution_failed` with no completed response samples. Sampled aggregate
RSS reached 680 MiB during the failed attempt; swap growth was zero. The
installed native compact source publisher reproduced `Bounds` before tensor
import. Before the accounting fix, the publisher priced every weight and bias
record at the widest operation output, requesting **6,074,287,793 bytes
(5.66 GiB)** for manifest and collection. With shape-aware accounting, the
checkpoint-free Rust regression constructs the 32+2 publisher at **66,524,873
bytes (63.44 MiB)** on the test host, below the unchanged **64 MiB** cap.
The reservation bounds gamma vectors and rotary projection norm blocks, with
scan scratch and temporary collection storage still charged. This result covers
construction from public config. The installed release wheel also constructed
and closed the pending publisher for this config.

The subsequent guarded end-to-end run on `dbb82497` passed construction but
completed no response. Sampled aggregate RSS peaked at **701 MiB** with zero
swap growth and no resource-policy failure. A diagnostic run located the
`Bounds` refusal at offset zero of `model.embed_tokens.weight`, the first
4,096-value checkpoint frame. The regression below reproduces it with zeros:
the publisher charges `visits × (frame_bytes + 1)` for work. Its first 16 KiB
frame requested 10,137,139,198,190,080 work units against a total ledger limit
of 999,999,933,639. The ledger refused before invoking the payload callback.
The shape-only scan/write quote for all 134,515,008 values across 32,893 frames
is **1.203 trillion** work units against **352.45 billion** remaining after setup.
This excludes outer append bookkeeping, seal and replay. Seal also scales the
constructor estimate by total checkpoint values; for this config, the resulting
integer would overflow `u64` even if every append succeeded.

Reproduce the constructor and first-frame checks without a checkpoint:

```sh
RUST_MIN_STACK=8388608 cargo test --locked -j 1 -p pllm-compiler --lib legacy_compact_smollm2_32_plus_2_publisher_gate -- --nocapture
```

For a host throughput check, the same F32-to-Q18 scanner and both snapshot
writers processed synthetic SmolLM2-shaped tensors on an Apple M5 in an
unoptimized Rust test:

| Sample | Values | Median of 3 | Quoted work |
| --- | ---: | ---: | ---: |
| Embedding slice, width 576 | 294,912 | 254 ms | 2.494 billion |
| Query projection, 576 × 576, 64-row norm blocks | 331,776 | 365 ms | 4.452 billion |

The benchmark process peaked at 16.2 MiB RSS. These samples include snapshot
creation, writes, finalization, and the projection's block norms. They exclude
publisher admission, seal, replay, and inference. A separate checkpoint-free
fixture confirmed seal reaches authenticated `TokenLookup` dispatch but
refuses before executing its unfunded body. Neither measurement establishes
a host-calibrated whole-import budget or trained-request latency.

```sh
RUST_MIN_STACK=8388608 cargo test --locked -j 1 -p pllm-compiler --lib smollm2_compact_scan_and_write_sample -- --ignored --nocapture --test-threads=1
RUST_MIN_STACK=8388608 cargo test --locked -j 1 -p pllm-compiler --lib authenticated_cursor_zero_dispatch_keeps_unfunded_lookup_body_closed -- --nocapture --test-threads=1
```

### Qwen 4+2 checkpoint-source cost

Reproduce the source geometry and conditional Legacy work operands using the
checked-in public config and native source contract. This reads no checkpoint
or tokenizer and uses synthetic commitment placeholders:

```sh
python -m examples.papers.puma_trained --qwen-source-cost
```

The pinned revision has 290 unique source tensors, 494,032,768 words and
120,717 tensor-local frames. The tied lookup/readout table is counted once.
The audit separates these owners:

| Owner | Cost on the pinned geometry |
| --- | --- |
| SDK checked-path indexing and file hashes | Two header/index parses through a completed publisher import, two full hashes at admission and two more around import. If all tensors are BF16, the four hash passes read 3,952,262,144 tensor bytes; frame import separately reads 988,065,536 tensor bytes. Metadata bytes and filesystem caching are excluded. |
| Native Legacy constructor | `compact_constructor_census!` charges 118,026,496 count work plus **5,909,722,104,064** width work before the reverse-norm quote. The width is the 151,936-way output, not the decoder's 896-wide hidden state. |
| Native Legacy append and seal | The installed append formula would request **96,832,730,539,225,600** work units for the first full frame, if reached. The later seal feed multiplication would overflow `u64`. Both reuse the constructor's width term as a multiplier. |
| Native snapshot owners | The disk reservation covers 1,976,131,072 bytes of raw F32 and 3,952,262,144 bytes each for collector and importer Q18, for 9,880,655,360 bytes total. These are payload reservation bytes, not RSS. |

The checkpoint-free historical native witness requested **19,863,938,743 bytes**
at construction against the 67,108,864-byte cap. Its guarded size-only
counterfactual lowers that request to **61,146,807 bytes** and hits the next gate:
**5,910,809,640,521** work requested against **982,325,138,312** remaining,
before construction. The width-square term accounts for over 99.98% of the
requested work. This is separate from a synthetic binding refusal and from
the SmolLM2 first-frame quote and its 352.45-billion balance above. It does
not establish a current trained Qwen gate.

The separate typed payload diagnostic charges 3,562,562,288,791 units for
collector leaves, including 824,560,725,972 for both writers. Even removing
both collector writes and the entire separately quoted replay-write subtotal
of 546,605,794,424 leaves **2,738,001,562,819** units in the collector alone,
above the 1-trillion source-work ceiling before outer publisher charges.
This is a conditional leaf quote, not the installed debit.

The test-only frame census independently enumerates success-path events for
the first full embedding frame. Each pass reads 16,384 raw F32 bytes, converts
4,096 Q18 words, and closes four matrix rows. Collection writes 49,152 bytes
across the raw and encoded files; replay reads the raw frame and writes another
32,768 encoded bytes. The typed collection scanner makes 4,096 SHA updates
over 32,768 bytes; the legacy scanner and replay importer each make one update
over the same byte count. The typed collection payload quote is **28,731,553**
work units. Even with the width term removed, the historical legacy append
operand is **1,933,864,136,960** units. These prices cover different work:
the census does not execute append or replay, and the typed payload quote
does not cover the whole legacy debit.

Reusing a hash result for reopened mutable files would not authenticate the
bytes sent to native. A safe reduction needs an admitted immutable byte owner
or a commitment verified against the exact buffers passed to the importer,
with failure retiring all provisional state. On seal the raw F32 source is
replayed into an independently checked importer; Q18 is not a lossless
substitute. Neither skipping path checks nor deleting a write fixes the
dominant debit. The next cut is the native constructor's width-square work
owner and its reuse in append/seal: account separately for bounded
shape/descriptor traversal and for actual frame and replay operations before
changing the debits.

The historical native census, guard and typed payload diagnostics can be
reproduced without model files:

```sh
RUST_MIN_STACK=8388608 cargo test --locked -j 1 -p pllm-compiler --lib historical_qwen_wide_shape_comparator_refuses_capacity -- --nocapture
RUST_MIN_STACK=8388608 cargo test --locked -j 1 -p pllm-compiler --lib legacy_compact_qwen_24_layer_dense_constructor_operands_reveal_unforced_work_gate -- --nocapture
RUST_MIN_STACK=8388608 cargo test --locked -j 1 -p pllm-compiler --lib pinned_qwen_metadata_inventory_and_legacy_negative_screen -- --nocapture
RUST_MIN_STACK=8388608 cargo test --locked -j 1 -p pllm-compiler --lib frame_census_tiny_and_bounds -- --nocapture
```

### Reproduce the screens and operator measurements

From the repository root with the installed wheel and the pinned snapshot
available locally (`SNAPSHOT`, `MODEL_ID`, `REVISION`):

```sh
python -m examples.papers.decoder_feasibility "$SNAPSHOT" --model-id "$MODEL_ID" --revision "$REVISION"
python -m examples.benchmarks.paper_primitives --paper gkm
python -m examples.benchmarks.paper_primitives --paper puma
python -m examples.benchmarks.shared_rescale --bits 16 --shift 7 --lanes 64 --samples 3
```

To reproduce the SmolLM2 candidate on a host meeting the trained resource policy,
set `SNAPSHOT` to the absolute path of the pinned SmolLM2 cache snapshot. Create a
fresh view and use the source-locked recipe (estimated RAM at launch, runtime floor ongoing,
8 GiB sampled aggregate RSS, zero swap growth):

```sh
view=$(mktemp -d target/smollm2.XXXXXXXX)
for name in config.json generation_config.json merges.txt model.safetensors \
    special_tokens_map.json tokenizer.json tokenizer_config.json vocab.json; do
    ln -s "$SNAPSHOT/$name" "$view/$name"
done
python -m examples.papers.puma_trained --estimate-smollm2 "$view"
python - "$view" <<'PY'
import sys
from pllm.metrics import benchmark_target
from examples.papers.puma_trained import smollm2_recipe
benchmark_target(**smollm2_recipe(sys.argv[1]), output=sys.argv[1] + "-response.json")
PY
```

Each operator report includes its configuration, implementation identities,
oracle, phase windows and exclusions. None of the operator measurements is a
serving benchmark. The matched serving gate still requires a common locked
checkpoint, appropriate state/verification checks and balanced replicates
under the [comparison plan](../../../paper/FRAMEWORK-REWRITE-PLAN.md).

On the December wheel the focused GKM conformance and shared-rescale suites
passed 151 tests, with seven opt-in checkpoint cases skipped. A broader SDK run
had 39 failures: 36 failed-request lifecycle/readmission cases and three generated
nonzero-body PUMA cases refused on the propagated RMSNorm interval. These
failures traced to two stale fixture expectations. Failure/cancellation retires
worker sessions but leaves failure history on the client; a fresh client can
complete the next request. The generated private-weight PUMA branch test assumed
four tokens, but the fallback renderer appended `assistant:` and produced six.
The six-token RMSNorm refusal is valid under the current proof; the intended
four-token fixture passes with its explicit template. The follow-up run covering
GKM checkpoint conformance, delegated and replicated SDKs, the PUMA trained
recipe, and both public-weight branch controls passed 288 tests. Seven opt-in
checkpoint cases were skipped; no trained serving result is implied.
