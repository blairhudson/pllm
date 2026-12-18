# Client-light WAN inference: anchor plus compute pool

**Objective:** maximize sustained, verified decode tokens/s for one interactive user.
Test 10 and 20 tokens/s as research targets (100 and 50 ms per committed token).
Develop on Qwen2.5-0.5B-Instruct; design for text inference on Qwen4-35B-A3B.
Neither throughput nor support for the target model is established.
Track 1 and 5 TPS milestones first; 30+ TPS is a stretch goal. Target an ordinary
phone or browser with no model weights, KV cache or preprocessing and ideally
under 1 KB combined client traffic per generated token.

## Fixed comparison contract

- Public weights already reside at each party. Report any other startup, key,
  inventory and cache costs separately. No transformer-body download, per-layer
  client work or client relay in the client-light candidate. The SDK protects
  inputs and reconstructs only permitted outputs. Count client work and bytes.
- Control: two independent online providers. Candidate: one independent anchor
  and one or more pool workers. Treat **all pool views combined** as one
  honest-but-curious adversary; also protect against the anchor alone. Neither
  may learn prompts, activations, state, token choices or secret access patterns.
  Anchor–pool collusion is outside this hypothesis. Worker count adds no trust.
  Require an explicit corruption/leakage analysis including preparation, metadata,
  timing, aborts and transcripts before accepting any candidate. A placement
  declaration or a transport experiment cannot establish privacy. Qualify
  malicious-provider verification separately.
- Shared full-duplex 100 Mbps down / 40 Mbps up **per party** across all flows,
  15 ms one way (30 ms RTT) on each WAN hop. Enforce via PLLM WAN emulation
  on every measured arm. Sweep RTT separately. Label estimates and local runs.
- Hold model revision, tokenizer, prompts, precision, sampling, resources and
  trust contract fixed within a comparison. Use greedy reference parity first.
  Include short and long contexts, varied tokens and early stop. Separate
  complete prefill/response from marginal decode after the first token.
- Always use or extend PLLM SDK components. Scripts select cases and report
  results. Keep model specifics in adapters or experiment inputs. Preserve
  losing methods as reusable, tested alternatives. Use ordinary benchmark
  output, not a parallel evidence system.

## Experiment sequence

| Gate | Experiment and control | Decision |
| --- | --- | --- |
| 1. Performance and privacy compiler | Price dependent request/reply vs simultaneous sends with a shared-party timeline. Replay equal public payloads over the SDK WAN pacer. Vary barriers, rows and workers; distinguish sharding from replication. | Find minimum commits per pass and time left for compute at 10/20 TPS. Search only admitted numeric, trust, memory and lifecycle contracts. Compare predictions to measured plans. |
| 2. Complete baseline | Audit the semantic plan, shared runtime, protected selector and numerical admission. Trace a two-provider dense decoder from private lookup through resident KV, final head, selection and feedback. Match a clear oracle and separately report prepared client-heavy performance. | Require complete operator coverage, reviewed truncation and session error budget, token and state parity, one-use material and fail-closed publication. Record blockers rather than filling gaps with clear operations. |
| 3. Per-layer interaction | Compare serial vs full-duplex masked exchanges, persistent connections, bounded independent round batches, prepared low-round SiLU/gating, fused normalization/projection and resident MLP/attention. Test full width, then a complete layer. | Measure dependent sends, all-link traffic, peak live state and refill cost. Batch only messages available at the same dependency boundary. |
| 4. Private sparse execution | Synthetic MoE first: vary expert count, top-k and skew. Compare private dispatch and expert MLP islands with a small evaluate-all control. Check joint worker view, padding, access patterns, routing weights and combine parity. | Require costs closer to active than total experts without disclosing routes. At 8 of 256, evaluating all routed experts costs 32× the active count. |
| 5. Target primitives | Validate provider-resident private n-gram/PLE lookup, Gated DeltaNet and causal convolution state, indexed full attention, four residual streams and shared expert. Include cache growth, rollback and private selection. | Independently match checkpoint semantics, ranges and state transitions. Bind capabilities through model-neutral IR and source adapters. |
| 6. Cross-layer execution | Compare 1, 2, 4, 8 and larger layer islands with asymmetric offline correlations and compact boundary messages. Charge every conversion and verification barrier. | Fewer actual dependencies must survive full traffic, memory and numerical accounting. Grouping layers in a scheduler alone removes no protocol waits. |
| 7. More commits per pass | Compare no draft, a dedicated protected drafter and native multi-token prediction where available. Batch target verification. Charge rejected rows, private acceptance, repair, all state rollback and terminal verification. | Match the target sequence exactly. Report accepted prefixes and actual commits per pass over held-out prompts; require higher verified TPS, not fewer target calls alone. |
| 8. Sustainable preparation | Compare pre-stocked bursts with repeated complete consumption and idle refill cycles. Test seeded and compressed material for arithmetic, lookup, routing and verification. | Measure generation, delivery, storage, burn and depletion; divide commits by full cycle time. No reuse or foreground refill. |
| 9. Flexible pool | Vary worker assignment across expert, layer, draft, encrypted compute, replication, continuous batching and preparation roles. Sweep RTT separately. | Identify the anchor bottleneck. Compare topology selection against fixed controls for latency and concurrency separately. |
| 10. Integrated qualification | Search compatible placement, batching, residency and pipeline plans. Progress from dense 0.5B to synthetic sparse, trained sparse layers and finally complete trained 35B-A3B. | Repeat matched enforced-WAN runs, including failures and resource ceilings. Promote only after end-to-end numerical, privacy, lifecycle and performance review. |

Target shape reference: [pinned Qwen4 configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json)
(40 layers, full attention every fourth layer, 256 routed experts, top-8,
one MTP layer). Verify source semantics before implementing each capability.

### Initial experiment grids

- Compiler: compare prepared inference, sharing, FuseFSS, SIGMA, PUMA, arithmetic
  garbling, HE and mixed regions only with explicit conversion contracts.
  Include worker capabilities, critical path, preparation capacity and client
  budgets. The anchor holds one private share; the pool jointly holds the other.
  Measure whether compact anchor work can shift most compute to the pool.
- MoE `(experts, active)`: `(8,2), (16,2), (32,4), (64,4), (128,8), (256,8)`.
  Compare oblivious permutation/dispatch, DPF/PIR access, prepared products,
  encrypted selection and batched routing. Compute near resident matrices.
- Speculation: depths 0/1/2/4/6, parallel heads, trees and adaptive depth.
  Include chat, math, code, agent, reasoning and structured tool workloads.
  Roll back recurrent, convolution, KV, n-gram and routing state together.
- One anchor plus `(online, dedicated preparation)` workers:
  `(1,0), (1,1), (2,1), (2,2), (3,2), (4,3), (5,4)`. Zero dedicated
  workers means shared resources, not permission to combine secret views.
  RTT: 5/10/15/30/50/80 ms.
- Qualification ladder: tiny dense → trained 0.5B → tiny MoE → reduced-width
  hybrid → full-width single layer → four-layer region → reduced-width 40
  layers → full trained text decoder → MTP → flexible pool. Long-context and
  multimodal expansion follow text qualification.

## Scorecard and stop rules

Record time to first token, median and tail inter-token latency, decode TPS,
whole-response TPS, sustained TPS, committed tokens per verification pass,
dependent one-way sends, directional bytes by party and phase, client CPU and
memory, provider work and peak memory, fresh material per commit and refill rate.
Report rejected candidates, missing costs and numerical/privacy failures.
Compare only matched scopes; never multiply speedups from independent probes.

With `c` committed tokens per pass at `t` TPS, the whole pass has `c/t` seconds.
For example, four commits at 20 TPS allow 200 ms. Six serialized RTTs consume
180 ms before serialization or compute. Four commitments are a hypothesis,
not a consequence of verifying four rows. A single 40 Mbps uplink can carry at
most 250,000 bytes per committed token at 20 TPS averaged over time. Additional
pool workers share the anchor's capacity. Count offline delivery too when it
uses the same link. A positive budget is necessary, never sufficient.

Stretch example for 20 TPS with five commits: 250 ms = ten one-way delays
(150 ms), 200 KB critical-path upload (40 ms), target compute (30 ms), drafting
(10 ms), verification/selection (10 ms) and overhead (10 ms). This assumes
one simultaneous exchange per four-layer region and no additional waits.
Test these assumptions independently; none is a measured model result.

## Gate 1: transport screen

Reproduce with `PYTHONPATH=python uv run --no-sync python scripts/probe_client_light_wan.py --output target/client-light-wan-100-40-rtt30.json`.
`pllm.metrics.WanTimeline` estimates shared-link time; `WanExchangeProbe`
replays the same public payloads over persistent, paced TCP connections.
`--repetitions 0` estimates only. Use `--rtt-ms` to vary propagation.

[First run](../evidence/client-light-wan-100-40-rtt30.json): median of three
passes per arm, 100/40 Mbps per party, 30 ms RTT.
Each barrier sends 896 eight-byte words per row **each way**, except the
stretch case (4,000 bytes per row each way). Sharding splits that payload;
replication sends a full copy per worker in both directions.

| Barriers × rows | Workers | Both directions, bytes/pass | Dependent ms | Simultaneous ms | Simultaneous fluid estimate ms |
| --- | --- | ---: | ---: | ---: | ---: |
| 24 × 1 | 1 | 344,064 | 799.1 | 400.0 | 394.4 |
| 24 × 4 | 1 | 1,376,256 | 869.1 | 436.6 | 497.6 |
| 6 × 4 | 1 | 344,064 | 217.2 | 109.7 | 124.4 |
| 6 × 4 | 4 sharded | 344,064 | 211.4 | 109.2 | 124.4 |
| 6 × 4 | 4 replicated | 1,376,256 | 352.0 | 211.6 | 227.6 |
| 10 × 5 stretch | 1 | 400,000 | 335.1 | 170.0 | 190.0 |

The pacer can accumulate 16 KiB of burst credit per direction while waiting
for propagation. The fluid estimate omits bursts and socket overhead. Use
measured traces for decisions near a deadline.

At 20 TPS, even four commits would leave the 24-barrier case over budget.
Six simultaneous barriers leave about 90 ms with four commits, 40 ms with
three, and a deficit with two. Sharding showed little transport benefit;
replication exceeded 200 ms. Prioritize fewer dependencies and measure how
many rows actually commit. Simultaneous sends require both messages to be
ready independently. These synthetic schedules exclude model work, client
traffic, preparation and verification; no private protocol or acceptance
rate has been established by this screen.

## Gate 2: private feedback control

With a current release wheel installed (see `CONTRIBUTING.md`), run
`uv run --no-sync python -m examples.benchmarks.client_light_feedback --output target/client-light-feedback`.
Use a new directory. The example creates one generated dense source and runs four
ordinary SDK benchmarks, each with a fresh request and no warmup. All parties
have shared 100/40 Mbps access; only the RTT and requested output count vary.

This is a diagnostic control: one layer, width two, vocabulary three, checked
energy Q12, batch delivery and tensor scheduling. Only embeddings, norms and
the head have nonzero weights. The independent scalar reference in
`tests/test_fss_sdk.py::test_checked_energy_generated_reference_discriminates_feedback`
predicts `1 → 2 → 0`. Repeating the first prefix or feeding back either wrong
ID changes the second selection. The benchmark checks decoded output digests
and token counts against this fixture.

FuseFSS uses a separate trusted dealer and two online share holders. It
recomputes the private prefix and releases the requested IDs together. The
difference between one and two selections includes changed preparation and
execution, so it cannot measure streaming inter-token time. This control lacks
resident KV reuse and malicious-provider verification. It does not qualify
the anchor-plus-pool trust model or trained Qwen.

### Measured feedback and traffic

All four requests passed the feedback and WAN checks with the same model
fingerprint. Each row links to one observation. Dealer time includes delivery;
holder time is the longer of the two concurrent native runs. Client CPU covers
the benchmark process during the request, including local emulation overhead.

| Selections | RTT | Response s | Dealer s | Holder s | Client CPU s | Client TCP bytes | All TCP bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [1](../evidence/fusefss-sdk/feedback-1-rtt5.json) | 5 ms | 4.279 | 0.917 | 2.410 | 0.510 | 84,551 | 3,911,237 |
| [1](../evidence/fusefss-sdk/feedback-1-rtt30.json) | 30 ms | 12.932 | 1.943 | 9.437 | 1.246 | 84,553 | 3,911,239 |
| [2](../evidence/fusefss-sdk/feedback-2-rtt5.json) | 5 ms | 9.719 | 3.895 | 4.841 | 0.972 | 84,576 | 14,268,632 |
| [2](../evidence/fusefss-sdk/feedback-2-rtt30.json) | 30 ms | 29.553 | 7.450 | 20.512 | 2.564 | 84,580 | 14,268,636 |

TCP counts cover both directions in each request, including setup, excluding
startup and packet headers. At 30 ms with two selections:

- **Client budget missed.** Online client bodies were 304 bytes sent and
  1,556 received (930 bytes/output combined). The full client stream cost
  42,290 bytes/output. The shared client process peaked at 130.56 MB over its
  lifetime; sampled aggregate RSS peaked at 449.58 MB for this arm. These
  measurements cannot isolate phone memory or compare fresh client peaks.
- **Dealer dominated traffic.** Dealer–holder streams carried 11,855,544 bytes
  (83% of all traffic); holder–holder streams carried 2,328,512. Delivery
  callbacks took 7.098 s of 7.450 s preparation.
- **Holder execution was most sensitive to RTT.** Raising RTT by 25 ms added
  19.83 s to response time, of which 15.67 s was in the holder interval.
  Peer stream sizes were identical.

### Holder exchanges

Startup prices the maximum two selections (549 frames per holder) even when
only one is requested. The example quotes each actual request with the SDK
and checks that **both** holders acknowledge exactly that many sends at both
RTTs. Operator counts come from the complete joined-ARS schedule, not timers.
The exchange column measures callback wall time on the slower holder, including
bridge, RPC and mailbox waits. Both holders send concurrently.

| Selections | Quoted / observed sends per holder | RMSNorm | Softmax | Rest | Exchange s at 5 / 30 ms RTT |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 253 / 253 | 204 | 16 | 33 | 2.083 / 9.065 |
| 2 | 549 / 549 | 414 | 68 | 67 | 4.033 / 19.433 |

At two selections, exchange callbacks explain 15.40 s of the 15.67 s holder
increase. RMSNorm accounts for 75.4% of sends, not necessarily that share of
time. The [normalization index](../../crates/pllm-garble/src/fusefss_backend/composition/norm.rs)
updates exponent and mantissa through 49 dependent selects each.

### Parallel RMSNorm

Add `--compare-rms` to the feedback command above. It runs the four
`tensor-v1` controls, then repeats them with `tensor-rms-v1` on the same
generated source. The [parallel index](../research/fusefss-sdk-reference.md#online-scheduling)
uses local subtraction for the exponent and 49 independent protected products
for the mantissa. Both schedules use the same checked energy tree, Q12 floors
and validity mask. Native tests cover exponent boundaries, mantissa carries,
wrapped candidates and invalid rows.

All eight requests matched the same model fingerprint, expected output and
both holders' quoted sends. Each cell links to one cold observation under the
same 100/40 Mbps per-party limits. The controls were rerun in this comparison.

| Selections | RTT | `tensor-v1` s | `tensor-rms-v1` s | Response reduction | Sends per holder (RMSNorm only) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 5 ms | [4.393](../evidence/fusefss-sdk/rms/feedback-1-rtt5.json) | [2.820](../evidence/fusefss-sdk/rms/parallel-feedback-1-rtt5.json) | 35.8% | 253 → 109 (204 → 60) |
| 1 | 30 ms | [13.049](../evidence/fusefss-sdk/rms/feedback-1-rtt30.json) | [7.627](../evidence/fusefss-sdk/rms/parallel-feedback-1-rtt30.json) | 41.5% | 253 → 109 (204 → 60) |
| 2 | 5 ms | [10.202](../evidence/fusefss-sdk/rms/feedback-2-rtt5.json) | [6.970](../evidence/fusefss-sdk/rms/parallel-feedback-2-rtt5.json) | 31.7% | 549 → 261 (414 → 126) |
| 2 | 30 ms | [30.207](../evidence/fusefss-sdk/rms/feedback-2-rtt30.json) | [18.724](../evidence/fusefss-sdk/rms/parallel-feedback-2-rtt30.json) | 38.0% | 549 → 261 (414 → 126) |

At two selections and 30 ms RTT:

- **Where time fell:** exchange callbacks dropped from 19.691 to 9.333 s,
  accounting for 10.36 s of the 11.48 s response reduction. Holder execution
  fell from 20.951 to 10.396 s and dealer preparation from 7.640 to 6.748 s.
- **Traffic:** all request streams fell from 14,268,636 to 12,685,000 bytes.
  Dealer–holder traffic fell from 11,855,544 to 11,116,950 bytes, still 88%
  of the new total. Client bodies stayed at 1,860 bytes online; complete
  client streams rose from 84,580 to 84,590 bytes, still over budget.
- **Memory:** the SDK priced the same 2,622,480 live array bytes per party.
  Combined reservation rose by 348 bytes to 16,467,438. Sampled aggregate
  peak RSS rose from 440.89 to 445.17 MB (providers: 316.26 to 318.13 MB).
  The client process spans arms; one sample per case cannot isolate the
  schedule's RSS effect. No guard tripped or sampled swap growth occurred.

### Width and offline preparation

The [SDK width sweep](../evidence/fusefss-sdk/width/README.md) completed
44 generated quotes at widths 2–896. At width 896, one layer, four inputs
and two selections, parallel indexing cuts sends per holder **5,545 → 4,105**
but saves only 70,560 of 853,035,344 fresh dealer bytes. RMSNorm still costs
644,487,360 bytes (75.6% of the parallel arm). Its 3,390 sends equal ten
single-row RMS passes: the bounded schedule loses cross-row batching here.
The small MLP and vocabulary make these fractions fixture-specific.

The [seeded product probe](../evidence/fusefss-sdk/seeded/README.md) saves
83.3% of encoded bytes locally at 4,096 products. Both arms matched 96,162
exact products each. Even before seed overhead, replacing all 473,176
triple pairs in the parallel width-896 quote saves at most 18,927,040 bytes
(2.2%). The [historical 0.5B ceiling](../research/fusefss-sdk-reference.md#seeded-product-savings-bound)
is 3.83% under its different numeric profile. Neither experiment measures
dealer wire traffic or sustained token rate.

### Full-width layer and resident KV

The [generated layer comparison](../evidence/fusefss-sdk/layer/README.md)
uses width 896, MLP width 4,864, 14 query heads, two KV heads and vocabulary
three. For four inputs and two selections with parallel RMSNorm, comparison
keys cost **1,414,215,152 of 1,470,268,304 fresh bytes** (96.2%). RMSNorm
and linear operations together account for 73.5% of those key bytes.

Replacing only the second pass's row-local replay with one new row projects
**901,950,832 fresh bytes** (−38.7%) and **3,914 sends per holder** (−36.7%).
Both full attention passes remain charged. At 100/40 Mbps, the SDK estimates
180.39 s to serialize that material from one dealer and 16.15 s for duplex
peer traffic, each in isolation. These are bandwidth estimates, not timings.

Keep parallel indexing. Next compare alternative protected normalization
and projection schedules against both byte budgets, including one-use
preparation. Even free comparison keys would leave 7.12 s of dealer upload
in the resident-KV estimate. A live private cache still needs state parity
and lifecycle checks. The 24-layer config passed geometry preflight; full
checked-energy pricing still requires source tensors and range proofs.

### Gate 3: shared layer on shaped TCP

The [four-arm shared layer](../evidence/client-light/shared-layer/README.md)
combines [Newton RMSNorm](../evidence/client-light/norm/README.md),
[compatible projection batching](../evidence/client-light/projection/README.md)
and [resident KV](../evidence/client-light/kv/README.md). At 30 ms RTT,
resident decode cut material by 75% without cutting waits. Gate/up batching
removed four exchanges. Hybrid exact floors then reduced exchanges from
343 to 136 and online decode from 5.87 to 2.34 s, at a cost of 1.15 s of
local decode preparation. This is one generated width-four layer, with
three supplied prefill rows and one decode row. Attention alone accounts
for 80 exchanges. Test reductions in dependent exchanges before scaling.

Separately, [relaying shared FuseFSS corrections](../evidence/client-light/delivery/README.md)
cut dealer upload 45% but increased total delivery by 4.13% in the local
comparison. It does not reduce online rounds or apply directly to this
arithmetic-sharing layer.

### Two resident layers and binary feedback

[Exhaustive two-way lookahead](../evidence/client-light/shared-feedback/README.md)
committed the same two decisions and 16 KV words as serial greedy feedback
on two generated layers. At 30 ms RTT, exchanges fell from 554 to 278 and
online time from 9.95 to 4.99 s. Local preparation grew from 3.82 to 7.91 s.
The layer boundary needs no message but does not remove dependencies inside
either layer. Even with perfect preparation, the 4.17 s propagation floor
exceeds the two-second budget for two decisions at 1 TPS. Prioritize reducing
attention and normalization exchanges and measuring issuance capacity before
widening speculation. Exhaustive branching is a binary control only.

### Reduced-round retest

[Tree expansion](../evidence/client-light/dpf-expansion/README.md) sped up
local 8-bit DPF preparation 5.12×. With this enabled throughout, the
[matched layer retest](../evidence/client-light/shared-layer/README.md#reducing-dependent-exchanges)
cut decode from 136 to 88 exchanges: six saved by attention arithmetic,
20 by tree carries and 22 by batching RMSNorm comparisons. Online time
fell from 2.34 to 1.50 s at 30 ms RTT. Attention still consumes 54 exchanges.

For [two-layer binary lookahead](../evidence/client-light/shared-feedback/README.md#reduced-round-follow-up),
both decisions and all 16 KV words matched. Exchanges fell from 278 to 181,
online time from 4.77 to 3.12 s and preparation plus online from 6.31 to
5.29 s. The reduced schedule requires 27% more material. Before scaling
width, target at least 48 further exchange savings per pair and local
issuance below two seconds. These are necessary, insufficient conditions
for sustained 1 TPS at 30 ms RTT.

### Exact lookup and shared-prefix retest

[Resident decode](../evidence/client-light/shared-layer/README.md#exact-reciprocal-lookup)
fell from 88 to 54 exchanges. On the [two-layer binary fixture](../evidence/client-light/shared-feedback/README.md#integrated-lookup-and-shared-prefix),
bounded lookup, shared prompt rows and four native expansion workers reached
111 exchanges, 1.898 s online and 0.170 s local preparation for two decisions
at 30 ms RTT. Matched native Newton took 3.433 s combined versus 2.068 s
for this combination. All tokens and selected KV words matched. Cancellation
and packet compression saved bytes but did not reduce exchanges.

The best pair missed 1 TPS including preparation by 68 ms. Next isolate
remaining sequential floors and test repeated pairs with fresh inventory
and continued KV before extrapolating. The 1.665 s propagation floor leaves
only 335 ms for all other work at 1 TPS without overlap. Neither sustained
refill nor a trained decoder is qualified.

### Sustained binary feedback: 1 TPS on the generated fixture

At 30 ms RTT with 100/40 Mbps per party, [budgeted exact floors](../evidence/client-light/sustained/README.md#budgeted-exact-floors)
met all pair targets: 62 exchanges, 1.078 s online, 54 ms local preparation
and 1.767 combined TPS. Certified zero-square attention beat both score
lookups on material without adding exchanges. Split-byte wide floors and
selective arithmetic tables then saved 43 exchanges on the pair.

With one inventory and persistent selected KV across 16 decisions, the
matched tree control reached 0.963 combined TPS and the budgeted schedule
reached **1.116**. All 16 decisions and 128 final KV words matched.
Only 10,356 bytes remained under the 2 MiB per-party key cap. The next
scaling constraint is whole-response material: reduce comparison cost
before increasing context, width and layers. [One-ahead preparation](../evidence/client-light/overlap/README.md)
saved 8% across independent responses; the sustained run uses no overlap.
That measurement excludes dealer delivery and repeated refill.

### Scaling and replenishment

On the same generated decoder, [compact keys](../evidence/client-light/compact-fss/)
cut 16-decision key bytes by 55.1%. [Common-row attention reuse](../evidence/client-light/attention-reuse/)
reduced floor demand from 14,064 to 11,728 elements. Together they used
777,058 key bytes per party. The [integrated sweep](../evidence/client-light/context/)
reached 20 decisions at 1.426 TPS including local preparation, with exact
token and KV parity. For a single pair, budgeted floors still won at 62
exchanges and 1.834 TPS. Neither the 48-exchange / 2 TPS pair target nor
the 1.5 TPS sustained target was reached.

[Three independent 16-decision cycles](../evidence/client-light/cycle/)
with attention reuse reached **1.394 TPS** with compact keys versus 0.987
with budgeted floors, charging dealer delivery and idle refill. Including
the initial fill gave 1.350 versus 0.906 TPS. All token and KV prefixes
matched. This generated fixture uses a test dealer and local client;
trained-model throughput and client WAN costs remain open.

### Extending context to 32 decisions

The [matched lookup cycles](../evidence/client-light/cycle/README.md#indexed-reciprocals-and-fused-scores)
used [native arithmetic](../evidence/client-light/native-arithmetic/) in all
arms. At 16 decisions, [adaptive floor allocation](../evidence/client-light/adaptive/)
raised replenished throughput from 1.287 to 1.525 TPS. Adding
[indexed reciprocals](../evidence/client-light/indexed/) reached **1.607 TPS**
and 1.550 TPS from cold. Adding [score fusion](../evidence/client-light/score-fusion/)
reduced exchanges from 62 to 60 per pair but delivered 1.574 TPS.

At 32 decisions, indexing reduced opened elements from 29,210 to 19,104
and fusion brought them to **15,776**, below the 16,384 cap. Both fused
allocators matched every token and KV prefix over three responses each.
The faster one reached **1.185 replenished TPS**, with 77–82 exchanges per
pair and 1,260 key bytes per party left under 2 MiB. The next constraint is
online time: even from READY stock this run reached only 1.306 TPS. The
48-exchange and 1.5 TPS targets remain open at this length.

The [shape sweep](../evidence/client-light/scaling/) hit the raw RMSNorm
domain limit at width 32. [Reduced-mean RMSNorm](../evidence/client-light/norm-scale/)
now admits widths 32, 64 and 128 for one pair with exact parity. All three
still exceed the element cap in the 16-decision width sweep. Depth eight
at width four took 283 exchanges for one pair (0.44 TPS online).

### Baseline decision: still open

The SDK's `shared_party` path already exercises party-local inventory burn,
shared MLP, RMSNorm and causal attention with resident KV. `shared_lookup`
has a dense reference encoder and `shared_output` projects shared logits,
but `ReferenceJointSelector` reconstructs both shares in one test process.
It cannot supply private selection or feedback. The binary probe instead
compares two shared coordinates. A separate [private tournament](../evidence/client-light/vocabulary/)
matched greedy tokens, selected embeddings and resident KV for 4, 16 and
256 candidates over three decisions. [Batched radix comparisons](../evidence/client-light/vocabulary-fast/)
cut standalone 256-way selection at width four from 1.321 to 0.781 s online
and three resident decisions from 8.405 to 7.198 s. At width 896, the
original 256-way selector exceeded the payload cap; the radix selector
completed in 0.791 s. These are separate peer measurements with local
preparation. Full-vocabulary trained decoding
remains open. `test_shared_mpc.py` rejects
probabilistic ring-64 truncation at 40 session bits and ten million openings.
Exact and FSS truncation have component tests; neither establishes a reviewed,
funded end-to-end numeric schedule. The FuseFSS control above cannot fill these
gaps by substituting its dealer, ring or full-prefix state contract.

For separate context, [prepared selective placement](../research/all-link-frontier-reference.md#wan-placement-with-public-artifacts-staged)
on trained Qwen2.5-0.5B with public artifacts staged, 100/40 Mbps and 30 ms RTT
took 39.18 s for 4+8 tokens (fixed placement, 13.90 s to first token, 22.68 MB
request streams). It staged 155.47 MB of public bundle bodies at the client.
Different work, client responsibilities and trust assumptions preclude a
speed comparison with the feedback fixture.
