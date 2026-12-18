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

First run: median of three passes per arm, 100/40 Mbps per party, 30 ms RTT.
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
