---
title: "PLLM: A Multi-Party Runtime and Full-Request Benchmark for Private LLM Inference"
description: "A multi-party runtime and full-request benchmark for comparing ten private inference adaptations with a prepared baseline."
author:
  - "Blair Hudson"
affiliation: "deployscience labs"
email: "blair@deployscience.com"
date: "7 December 2026"
documentclass: article
classoption: [twocolumn, letterpaper]
fontsize: 10pt
geometry: [letterpaper, margin=0.72in]
colorlinks: true
linkcolor: black
urlcolor: blue
citecolor: black
bibliography: paper/references.bib
pdf: "paper.pdf"
source: "paper-source.zip"
arxiv: "paper-arxiv-source.zip"
abstract: |
  Private LLM inference lets providers compute on a request while limiting what they can learn about the prompt, intermediate states and output. Using idle consumer hardware for confidential workloads requires knowing what the client still pays in computation, memory and traffic. PLLM enforces where each adapted operation runs and times the complete request. We compare Qwen SDK requests with public weights staged before timing and request-specific preparation charged. Provider links use simulated 100 Mbps download and 40 Mbps upload per party, with 30 ms round-trip delay. The prepared baseline took 26.22 s and transferred 12.78 MB. The SIGMA adaptation had the lowest client peak memory (217 MiB), but took 19.2 minutes and transferred 716.10 MB of message bodies. All cases returned the same two tokens, but the adaptations protect different operations. PLLM provides a reproducible benchmark for measuring these tradeoffs.
---

# 1 Private inference in PLLM

In private LLM inference, a client buys computation without disclosing the
contents of its request to the providers. A law firm asking for a summary of
a privileged memo must protect both the memo and the summary, including token
indices and cached attention states from which their contents might be inferred.
Encrypting a connection protects the text in transit; a conventional inference
server still reads it. A private protocol must specify what each provider or
permitted coalition can learn: request length and timing, for example, may
remain visible. Here the model weights are public; the firm's data are private.

![Figure 1. Prepared private inference with one preparation provider and one online inference provider. Before the request, Preparation supplies Inference with a one-use correction. During the request, the client exchanges masked values only with Inference. The providers must not collude.](figures/prepared-topology.png)

Confidential computing offers a related route: the client can attest a trusted
execution environment (TEE) and entrust plaintext to code running inside it.
Azure, for example, supports attestation across an AMD EPYC CPU and an
NVIDIA H100 GPU [@azureconfidentialgpu]. Applying that model to a consumer
GPU requires remote attestation covering both the device and the code handling plaintext.
Cryptographic protocols offer a different basis for trust:
providers can compute on encrypted values or on shares that individually hide
the protected contents. In principle, this opens idle Apple M-series machines and
consumer GPUs to enterprise workloads whose owners cannot disclose the data
to the machine operators.

For clients that can run a workload locally or rent trusted hardware, the
economic comparison is cost per acceptable response, including work the
client still performs. Offloading must also meet the deadline over the
available wide-area network (WAN) and preserve confidentiality under the
actual provider arrangement. Two nominally independent workers controlled by
the same operator cannot satisfy a non-collusion requirement.

PLLM executes each operator at its declared location and times the request
that contains it, distinguishing a client-side arithmetic change from an offload.
*Prefill* processes the prompt; *cached decode*
feeds a selected token back through the model. We exercise both to ask: for a
fixed request, how do client, provider and network costs differ across
placements and protocols?

## 1.1 Trust and the prepared baseline

To multiply a private activation $x$ by a public matrix $W$, the trusted client
can give two workers additive shares whose sum is $x$. Their products then
sum to $Wx$. The prepared baseline moves one product offline. The client
supplies fresh seeds for masks $r,s$ to Preparation, which sends $Wr-s$ to Inference. Online,
Inference receives $x-r$ and returns $W(x-r)+(Wr-s)=Wx-s$. The client adds
$s$ to recover $Wx$ in the same ring. The client retains attention, nonlinear
work and the key–value (KV) cache. Preparation can remain idle online. Model
delivery can be amortized across requests; each correction can be used only once.

This baseline assumes authenticated confidential channels and two semi-honest
providers that follow the protocol and do not collude; sizes, lengths and
timing remain visible. Running separate processes on one host allows per-role measurement; it
does not demonstrate that independent operators hold their secrets.

## 1.2 From configuration to execution

![Figure 2. From an experiment specification to an SDK response. An unsupported composition fails admission rather than silently running an operation in cleartext.](figures/request-execution.png)

An experiment fixes the operators, their permitted inputs and their placement.
The compiler binds these choices to an executable schedule. For example, a
client-local softmax does not satisfy a specification that assigns softmax to
an encrypted evaluator, even if both return the same token. An automated
search can therefore vary one placement or arithmetic rule and compare
full-request reports for the schedules that actually ran.

# 2 What to measure in private inference

Section 3 identifies which of these deployment metrics the benchmark captures.

**Confidentiality and correctness.** Specify protected values, permitted
disclosures and who may collude. Separately, state whether the client can
verify a reply. Compare costs only among designs that meet the client's
requirements. Matching two tokens checks one input; it establishes neither
protocol security nor quality on held-out tasks. Numerical parity requires a
separate comparison against a clear reference.

**Memory determines feasibility.** Measure the trusted client's resident
memory high-water mark in a fresh process. The study budgets are Low (256 MiB),
Medium (2 GiB) and High (16 GiB). A process above a ceiling rules that tier out;
a process below it does not establish a whole-device bound. On the remote side,
report the maximum over time of the sum of resident memory across workers.
Adding their individual peaks
can charge memory that was never in use together.

**CPU and disk locate the work.** CPU-seconds add across workers even when they
run concurrently; elapsed seconds measure the user's wait. Rank provider CPU
only over the same time window.
Measure stored weights, preprocessing inventory and disk
I/O separately: moving a table can free client memory while duplicating storage
and reads across providers.

**Traffic depends on who pays and when.** Count directed bytes once per link.
Distinguish client uploads, client downloads and transfers between providers;
only uploads consume the client's uplink. Separate startup and preparation from recurring online
transfers. Serialized bodies exclude transport headers and retransmissions.
An unmetered evaluator link contributes an unknown number of bytes, not zero.
For WAN feasibility, also count sequential exchanges: a small reply can still
cost a full round trip before the next layer can start. Measure uplink and
downlink separately and test at the intended bandwidth and round-trip time.

**When can the client use the output?** Time the first output from online
dispatch. Verification can postpone release until the whole answer is available.
Full-request time runs from request start through completion, including
request preparation but excluding process launch and teardown. Returned tokens
divided by full-request seconds measures throughput over the request; subsequent
decode rate measures only generation after the first output.

**Cost per accepted response is the economic test.** Sum client compute,
storage and transfer costs with all billed worker time, storage and traffic,
including costs of failed attempts. Divide by the number of answers meeting
the workload's quality, confidentiality and deadline criteria.
Compare the trusted alternative under the same workload, session length,
deadline, quality and confidentiality requirements.

# 3 Ten adaptations against the prepared baseline

## 3.1 What the ten papers contribute

The papers differ in what leaves the client, how it is represented and whether
the client can verify the result. For each published protocol we identify the
operation timed in PLLM; the results compare those adaptations.

**Verifiable delegation.** Gupta, Katz and Miers (GKM) split open-weight
inference across two non-colluding servers; material published by the model
owner lets the client verify their work [@gupta2026outsourcing]. Our GKM
request delegates fixed-point linear operations, keeps nonlinear state on
the client and gates release on whole-response verification. The main
configuration sends full shares and builds verification material for each
request. GKM's evaluated system compresses one share to a seed, reuses
model-owner commitments and uses GPU workers. Maverick targets
matrix–vector products with pseudorandom input masks and a batch verification
protocol that requires no trusted setup [@merbaum2026maverick]. In our
Maverick request a separate evaluator process on the benchmark host computes
the first layer's query, key and value projections. The SDK checks each
projection before use. This path omits the paper's two-level batch check.

**Computing on shares.** SIGMA uses function secret sharing (FSS): offline
keys let two online parties evaluate nonlinear functions such as the SiLU activation on
masked inputs, with GPU acceleration in the source system [@gupta2024sigma].
In the SIGMA adaptation two workers evaluate masked gated SiLU; the client keeps
the remaining decoder state. The FuseFSS compiler batches
comparisons and interval lookups for piecewise functions [@ma2026fusefss].
Inside the client, two evaluators apply a shared fixed-point floor rescale to
32 first-layer MLP channels. PUMA instead designs low-cost
approximations for three-party computation on replicated shares, including
softmax without retraining the model [@dong2023puma]. We measure its clipped
softmax in the client. The local FuseFSS and PUMA substitutions therefore
do not measure the network savings of the original systems.

**Packing encrypted computation.** BumbleBee reduces communication in
two-party inference by packing matrix products into ciphertexts and using
specialized protocols for nonlinear activations [@lu2025bumblebee]. Our
client retains the table and performs both encrypted embedding lookup and
repacking. NEXUS
targets one encrypted input and one encrypted result: it compresses
ciphertexts and folds packed slots to avoid intermediate client exchanges
[@zhang2025nexus]. THOR also avoids interaction, but organizes matrices by
diagonal and uses iterative approximations for nonlinear functions
[@moon2024thor]. On encrypted scores for one first-layer attention head,
a separate evaluator runs repeated-squaring softmax for NEXUS or
square-and-normalize softmax for THOR. Neither row measures a fully
non-interactive decoder.

**Encrypted state and lookup during generation.** CacheMir packs encrypted attention keys
and values for reuse across tokens and chooses where to refresh ciphertexts
with that cache in mind [@yu2026cachemir]. Our evaluator retains an encrypted
slice of two features in each of two first-layer heads across prefill and
decode. ROSETTA chooses between approximate packed arithmetic (CKKS)
and segmented encrypted table lookups (TFHE) for nonlinear operators
[@yu2026rosetta]. Our client
evaluates a reciprocal lookup in one head using integer homomorphic encryption
(BFV). This tests the lookup's role without measuring the cost of ROSETTA's
scheme conversion.

## 3.2 Workload

We sampled one request per case in a fresh SDK process on one Apple M5, with
single-threaded numerical kernels, a pinned Qwen2.5-0.5B-Instruct checkpoint
already on disk and no inference warmup. Native TCP relays enforced 100 Mbps
download and 40 Mbps upload per party, shared across concurrent flows in each
direction, and added 30 ms round-trip delay per inter-party hop. The auxiliary
evaluators for Maverick, CacheMir, NEXUS and THOR used unshaped local links.
The relay does not simulate packet loss or congestion on a live Internet path.

The roles loaded from a cached public checkpoint, and the SDK staged any
client weight bundle before request timing. No timed request transferred
a public weight bundle. In-request disk paging, fresh private preparation
and verification were timed. The prompt `The quick brown fox` contains four
tokens; selecting the second output token requires one cached decode step after
prefill. Each completed request returned ` jumps over` and stopped at the
configured limit. The SDK status was `incomplete` because of
`max_output_tokens`: the fixed-length benchmark succeeded, but did not test
whether a user would accept the answer. SDK counters recorded zero plaintext
prompts or token IDs sent to workers. They do not test what metadata or
colluding providers could reveal.

The baseline is the `prepared` arm of the same benchmark as PUMA's `clipped`
arm. All adaptations except GKM and SIGMA use prepared W8A8 (eight-bit
weights and activations) for the remaining linear layers.

## 3.3 Measurements

The prepared baseline took 26.22 s and exchanged 12.78 MB including fresh
private preparation. GKM exchanged 87.23 MB, including its request-scoped
verification publication and admission, and released its first verified text
145.67 s after online dispatch. SIGMA completed on a third attempt with a
later SDK build after two host memory-pressure stops. It took 1,151.63 s
and exchanged 716.10 MB of message bodies, including 595.26 MB of fresh
party keys. The client relayed the workers' protocol messages, so both legs
of each relay are counted as client-facing traffic.

![Figure 3. One completed request per row with public weights already staged. Lower values lie to the left on each logarithmic axis. Solid vertical lines mark the prepared baseline; the dashed line marks 256 MiB. Hollow traffic markers omit an evaluator link.](figures/request-comparison.png){.wide}

::: {.column-tables}

| SDK case | MiB | CPU: client / roles | MB: client / peer |
| :--- | ---: | ---: | ---: |
| *Prepared baseline* | *461* | 7.11 / **1.17** | *8.07 / 4.71* |
| [SIGMA]{data-paper-rule=above} | **217** | 158.10 / 76.60 | 716.10 / 0.00 |
| FuseFSS | 466 | **6.15** / 1.53 | 8.07 / 4.71 |
| PUMA | 466 | **6.15** / 1.65 | 8.07 / 4.71 |
| Maverick | 520 | 8.36 / 1.42* | 8.04 / 4.69* |
| ROSETTA | 777 | 9.98 / 1.48 | 8.07 / 4.71 |
| CacheMir | 882 | 6.61 / 1.17* | 8.07 / 4.71* |
| NEXUS | 1,548 | 10.53 / 1.02* | 8.07 / 4.71* |
| THOR | 1,432 | 10.65 / 1.32* | 8.07 / 4.71* |
| BumbleBee | 500 | 22.73 / 1.48 | 8.07 / 4.71 |
| GKM | 1,747 | 58.40 / 44.58 | 87.23 / 0.00 |

**Table 1.** Resource costs. RSS: SDK process high-water mark, including public staging.
CPU: client / summed provider CPU-seconds over the request window. MB:
client-facing / between-provider message bodies over the same window. A
zero between providers describes the topology. Bold marks the lowest
comparable RSS and CPU observations. Asterisks mark omitted evaluator CPU
and links. Dashes denote unavailable results. Simultaneous
aggregate worker RSS and disk use are unavailable for this comparison.

| SDK case | First output (s) | Full (s) | MB: online / full |
| :--- | ---: | ---: | ---: |
| *Prepared baseline* | *9.62* | *26.22* | **8.05 / 12.78** |
| [SIGMA]{data-paper-rule=above} | 913.29 | 1,151.63 | 716.10 / 716.10 |
| FuseFSS | **9.32** | **25.90** | **8.05 / 12.78** |
| PUMA | 9.36 | 25.94 | **8.05 / 12.78** |
| Maverick | 11.47 | 29.34 | 8.01 / 12.73* |
| ROSETTA | 11.71 | 29.70 | **8.05 / 12.78** |
| CacheMir | 11.25 | 28.61 | 8.05 / 12.78* |
| NEXUS | 15.94 | 35.65 | 8.05 / 12.78* |
| THOR | 16.25 | 36.31 | 8.05 / 12.78* |
| BumbleBee | 22.70 | 41.66 | **8.05 / 12.78** |
| GKM | 145.67 | 146.52 | 44.52 / 87.23 |

**Table 2.** Response performance. First output: online dispatch to first token or, for GKM, release
of verified text. Full: request start to completion, including fresh private
preparation. Traffic counts message bodies on covered links in decimal MB.
Asterisks mark omitted evaluator traffic; bold marks minima and ties at the
precision shown among rows with comparable coverage.

:::

## 3.4 Closer matches to three source protocols

**GKM seeded sharing.** On the same Qwen 4+2 WAN workload, with fresh CPU
processes and an exact state audit in every arm, we compared the main
full-share configuration, seeded ring64 batches and seeded exact-width
batches. The two seeded arms expand a share locally from a fresh seed,
as in the source protocol. Across two runs per arm, median request TCP stream
traffic was 87.73, 79.78 and 70.57 MB, respectively; median full-request times
were 124.29, 93.45 and 92.39 s. All six requests passed the final verifier and
agreed on all logits, active KV, history and token choices. Compare the two
seeded arms to isolate packing: it saved 11.5% of request traffic in both
pairs, with one faster and one slower request. The full-share arm uses a
different schedule and the seeded arms add a pseudorandom-generator
assumption. All three still charge fresh verification publication and use CPU
workers.

**Maverick's batch verifier.** A same-host probe uses the two-level check
on first-layer Q/K tiles during prefill and cached decode, with the same
prompt and output length. All 640 live outputs match an integer oracle;
modifying either an original or an auxiliary reply leaves the batch
unreleased. The selected IDs match FP32. The verifier and evaluator share
a trusted capsule and use uncertified codes. The probe checks each tile
batch and does not verify the full decoder.

**FuseFSS across two evaluator processes.** On the same workload, one probe
keeps softmax and the weighted value sum shared for one attention head;
all 320 context values match a fixed-point oracle. A second covers all
4,864 channels of the first gated MLP through SiLU, multiplication,
signed rescale and down projection. The fused rescale cut peer exchanges
from 1,490 to 1,420 and increased framed traffic across roles from
730.29 to 732.43 MB, including dealer material and public setup.
All 4,480 projected values per run matched an independent integer oracle
and both selected IDs matched FP32. The Maverick and FuseFSS probes cover
parts of the decoder on one host; their measurements stay outside the
WAN request table.

# 4 Interpretation and research directions

**Public provisioning changes which bytes matter.** Staging the public bundle
transferred 145.98 MB to the prepared client before timing. With that cost
already paid, its timed request exchanged 8.05 MB online and 12.78 MB overall.
GKM uses pinned public files instead of the prepared bundle. Its 87.23 MB
includes work charged to the request, and its late release buys a different
property: verification of the delegated work. Report public provisioning
separately and vary session length to assess its effect on deployment cost.

**Client memory alone misses remote protocol costs.** SIGMA's paged
two-worker adaptation used 53% less peak client memory than the prepared
baseline on this request, but took about 44 times as long. The measured
path relays 11 dependent exchanges per 256-lane chunk through the client.
Batching independent chunks and measuring the resulting round trips and
key traffic would test whether the lower-memory placement can meet a WAN
deadline.

**Small differences need replication and comparable protection.** FuseFSS
recorded the shortest request, but both it and PUMA finished within 0.33 s of
the baseline. One observation each cannot resolve a speedup, and both changed
operators inside the trusted client. The ledgers omit evaluator CPU and links
for Maverick, CacheMir, NEXUS and THOR; BumbleBee and ROSETTA perform their
encrypted operations inside the measured client. With every link and worker
metered, do timing differences persist across fresh processes and prompt
lengths at matched capacity and trust? Separately, do the approximations
preserve answer quality on held-out tasks?

For idle-capacity deployment, the next comparison is against trusted local
execution and an equivalently trusted rental, at observed utilization and
prices. A simulated access link isolates bandwidth and delay on one host.
Independent hosts are needed to establish deployed traffic, latency, custody
and cost. Whole-device memory and simultaneous provider memory are separate
measurements from the SDK-process peak.

**Code and reproduction.** The PLLM source code is available at
<https://github.com/blairhudson/pllm>. In that repository,
`examples/papers/runnable/README.md` gives the checkpoint revision, WAN-request
commands, mapping from SDK report fields to both tables, and the
experiments for Section 3.4.

# Appendix A. FuseFSS in the SDK

FuseFSS had the shortest observed request (25.90 s, Table 2). The listing
takes the pinned Qwen checkpoint as a PLLM `Model` and builds the WAN request
target. The dealer and both rescale evaluators stay in the trusted client.

```python
from pllm import Deployment, ExecutionBudget, Experiment
from pllm.deployment import LinkConditions
from pllm.deployment.wan import BENCHMARK_WAN
from pllm.kernels import Cpu
from pllm.metrics import BenchmarkTarget, Scenario
from pllm.preparation import PreparedInventory
from pllm.profiles import MaskedLinearCpu
from pllm.quantization import SymmetricPerRow

def fusefss_target(model):
    pipeline = MaskedLinearCpu(
        model, kernels=Cpu(threads=1),
        inventory=PreparedInventory(
            "request-sized", refill="on-demand",
        ),
        quantization=SymmetricPerRow(
            gated_rescale="shared_q24_to_q12",
        ),
    )
    run = Experiment(
        "fusefss", pipeline,
        Deployment.local(root=".pllm/papers/fusefss-rescale"),
        ExecutionBudget(1, 4, 2),
    )
    return BenchmarkTarget.response(
        run, backend="native", local_dispatch=True,
        wan=BENCHMARK_WAN, public_model_ready=True,
        link_conditions=LinkConditions(latency_ms=15.0),
        scenario=Scenario.cold(max_output_tokens=2),
        expected_input_tokens=4, expected_output_tokens=2,
    )
```

`examples/benchmarks/qwen_paper_sdk.py` supplies the four prompt tokens,
executes the matched target and writes the benchmark report.

# References
