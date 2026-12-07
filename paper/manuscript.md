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
  Private LLM inference lets providers compute on a request while limiting what they can learn about the prompt, intermediate states and output. Idle consumer hardware could serve confidential workloads if the remaining client computation, memory and traffic are affordable. PLLM enforces where each adapted operation runs and measures the complete request: changing the arithmetic on the client and delegating it to a provider are distinct experiments. We ran ten adaptations and a prepared baseline once each on the same open-weight Qwen request; all returned the same two tokens. The SIGMA adaptation had the lowest client-process peak (207 MiB) but exchanged 716 MB online. Among cases with complete message-body accounting, GKM exchanged the fewest bytes including setup (87 MB); it withheld output until verification and released text 76 s after online dispatch. We release PLLM and its source code so researchers can reproduce the benchmark and compare new methods on the same workload.
---

# 1 Private inference in PLLM

In private LLM inference, a client delegates computation to providers while
protecting the contents of its request from them. Consider a law firm asking
a model to summarize a privileged memo. It wants to buy computation without
giving the seller the memo, the summary, or a way to recover either from
intermediate values.
Encrypting a connection protects the text in transit; a conventional inference
server still reads it. A private protocol must specify what each provider or
permitted coalition can learn: request length and timing, for example, may
remain visible. Token indices and cached attention keys and values can reveal
content. Here the model weights are public; the firm's data are private.

![Figure 1. Prepared private inference with one offline and one online provider. Before the request, Preparation supplies Inference with a one-use correction. During the request, the client exchanges masked values only with Inference. The providers must not collude.](figures/prepared-topology.png)

Confidential computing offers a related route: the client can attest a trusted
execution environment (TEE) and entrust plaintext to code running inside it.
Azure, for example, supports attestation across an AMD EPYC CPU and an
NVIDIA H100 GPU [@azureconfidentialgpu]. Consumer security hardware does not
necessarily let a remote client attest general-purpose GPU inference.
Cryptographic protocols offer a different basis for trust:
providers can compute on encrypted values or on shares that are individually
uninformative. In principle, this opens idle Apple M-series machines and
consumer GPUs to enterprise workloads whose owners cannot disclose the data
to the machine operators.

For clients that can run a workload locally or rent trusted hardware, the
economic comparison is cost per acceptable response, including work the
client still performs. Offloading must also meet the deadline over the
available wide-area network (WAN) and preserve confidentiality under the
actual provider arrangement. Two nominally independent workers controlled by
the same operator cannot satisfy a non-collusion requirement.

PLLM's multi-party runtime executes model operations where the experiment
assigns them: on the client or at a specified provider. Its benchmark measures
the complete request. This distinguishes a change to client arithmetic from an
offload of the same operation. *Prefill* processes the prompt; *cached decode*
feeds a selected token back through the model. We exercise both to ask: for a
fixed request, which costs move between client, providers and network when
the protected operation changes?

## 1.1 Trust and the prepared baseline

To multiply a private activation $x$ by a public matrix $W$, the trusted client
can give two workers additive shares whose sum is $x$. Their products then
sum to $Wx$. The prepared baseline moves one product offline. The client
supplies fresh masks $r,s$ to Preparation, which sends $Wr-s$ to Inference. Online,
Inference receives $x-r$ and returns $W(x-r)+(Wr-s)=Wx-s$. The client adds
$s$ to recover $Wx$ in the same ring. The client retains attention, nonlinear
work and the key–value (KV) cache. Preparation can remain idle online. Model
delivery can be amortized across requests; each correction can be used only once.

This baseline assumes authenticated confidential channels and two semi-honest
providers that follow the protocol and do not collude; sizes, lengths and
timing remain visible. Running separate processes on one host measures their costs; it
does not demonstrate that independent operators hold their secrets.

## 1.2 From configuration to execution

![Figure 2. From an experiment specification to an accepted SDK response. An unsupported composition fails admission rather than silently running an operation in cleartext.](figures/request-execution.png)

An experiment fixes the operators, their permitted inputs and their placement.
The compiler binds these choices to an executable schedule. For example, a
client-local softmax does not satisfy a specification that assigns softmax to
an encrypted evaluator, even if both return the same token. An automated
search can therefore vary one placement or arithmetic rule and compare
full-request reports for the schedules that actually ran.

# 2 What to measure in private inference

We define the measurements needed for a deployment decision. Section 3
identifies which of them the benchmark captures.

**Confidentiality and correctness.** Specify protected values, permitted
disclosures and who may collude. Separately, state whether the client can
verify a reply. Compare costs only among designs that meet the client's
requirements. A successful request is not a security review. Matching a short
output checks that example; numerical agreement with a clear reference and
quality on held-out tasks require different tests.

**Memory determines feasibility.** Measure the trusted client's resident
memory high-water mark in a fresh process. The study budgets are Low (256 MiB),
Medium (2 GiB) and High (16 GiB). A process above a ceiling rules that tier out;
a process below it does not establish a whole-device bound. On the remote side,
report the maximum over time of the sum of resident memory across workers.
Adding their individual peaks
can charge memory that was never in use together.

**CPU and disk locate the work.** CPU-seconds add across workers even when they
run concurrently; elapsed seconds measure the user's wait. A provider-lifetime
counter cannot be ranked against one that stops at the first response.
Measure stored weights, preprocessing inventory and disk
I/O separately: moving a table can free client memory while duplicating storage
and reads across providers.

**Traffic depends on who pays and when.** Count directed bytes once per link.
Distinguish client uploads, client downloads and transfers between providers;
only uploads consume the client's uplink. Separate startup and preparation from recurring online
transfers. Serialized bodies exclude transport headers and retransmissions.
Traffic on unmetered evaluator links is unknown.
For WAN feasibility, also count sequential exchanges: a small reply can still
cost a full round trip before the next layer can start. Measure uplink and
downlink separately and test at the intended bandwidth and round-trip time.

**When can the client use the output?** First text is timed from online
dispatch to release of usable text. Full-request time runs from request start
through completion, including request preparation. Accepted tokens divided
by full-request seconds applies to streaming and buffered responses alike; it
is not the rate of decoding after the first token. Verification can postpone
release until the whole answer is available.

**Cost per accepted response is the economic test.** Sum client compute,
storage and transfer costs with all billed worker time, storage and traffic,
including costs of failed attempts. Divide by the number of accepted responses.
Compare the trusted alternative under the same workload, session length,
deadline, quality and confidentiality requirements.
CPU-seconds and bytes explain where a bill might arise; neither is a price.

# 3 Ten adaptations against the prepared baseline

## 3.1 What the ten papers contribute

The ten papers delegate different work: verifiable linear maps, nonlinear
operations on shares, or computation and state on ciphertexts. For each we
distinguish the published protocol from the operation timed in PLLM. The
benchmark compares these adaptations; it does not rank the published systems.

**Verifiable delegation.** Gupta, Katz and Miers (GKM) split open-weight
inference across two non-colluding servers; material published by the model
owner lets the client verify their work [@gupta2026outsourcing]. Our GKM
request delegates fixed-point linear operations, keeps nonlinear state on
the client and gates release on whole-response verification. Maverick targets
matrix–vector products with pseudorandom input masks and a batch verification
protocol that requires no trusted setup [@merbaum2026maverick]. In our
Maverick request a local evaluator computes the first layer's query, key and
value projections. The SDK checks these products before use; GKM instead
gates release of the entire response.

**Computing on shares.** SIGMA uses function secret sharing (FSS): offline
keys let two online parties evaluate nonlinear functions such as the SiLU activation on
masked inputs, with GPU acceleration in the source system [@gupta2024sigma].
In the SIGMA adaptation two workers evaluate masked gated SiLU; the client keeps
the remaining decoder state. The FuseFSS compiler batches
comparisons and interval lookups for piecewise functions [@ma2026fusefss].
Our request exercises shared floor rescaling on 32 gated channels in the first
layer, with both evaluators inside the client. PUMA instead designs low-cost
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
[@moon2024thor]. In the NEXUS and THOR requests, a separate evaluator applies
the respective softmax approximation to encrypted scores for one first-layer
attention head. Neither row measures a fully
non-interactive decoder.

**Encrypted state and lookup during generation.** CacheMir packs encrypted attention keys
and values for reuse across tokens and chooses where to refresh ciphertexts
with that cache in mind [@yu2026cachemir]. Our evaluator retains an encrypted
slice of two features in each of two first-layer heads across prefill and
decode. ROSETTA chooses between approximate packed arithmetic (CKKS)
and segmented encrypted table lookups (TFHE) for nonlinear operators
[@yu2026rosetta]. Our client
tests a reciprocal lookup in one head using integer homomorphic encryption
(BFV). This tests the lookup's role without measuring the cost of ROSETTA's
scheme conversion.

## 3.2 Workload

We ran one request per case, each in a fresh SDK process on one Apple M5
with loopback providers, single-threaded numerical kernels, a cached
Qwen2.5-0.5B-Instruct checkpoint and no warmup. The prompt `The quick brown fox`
contains four tokens. A two-token output budget exercises prefill and cached
decode; greedy selection returned ` jumps over` in all eleven cases. Transfer
audits recorded no plaintext prompts or token IDs sent to workers. They did
not test what metadata or colluding providers could reveal.

The baseline is the unmodified `prepared` arm paired with PUMA's `clipped`
arm. All adaptations except GKM and SIGMA use prepared W8A8 (eight-bit
weights and activations) for the remaining linear layers. GKM and SIGMA used a different SDK version
from the other cases, but all cases used the same native binary.

## 3.3 Measurements

SIGMA combined the smallest client-process peak (207 MiB) with the most
recorded client-facing traffic (840.94 MB including setup; Table 1). Among
complete message-body ledgers, GKM had the least traffic including setup
(87.23 MB), yet released its first text last, 76.06 s after online dispatch
(Table 2).

::: {.column-tables}

| SDK case | RSS (MiB) | CPU (s) | Network (MB) |
| :--- | ---: | ---: | ---: |
| *Prepared baseline* | *463* | *6.48 / 9.55* | *154.05 / 59.81* |
| [SIGMA]{data-paper-rule=above} | **207** | 34.68 / 25.39 | 840.94 / 0.00 |
| FuseFSS | 465 | **6.46** / 9.43 | 154.05 / 59.81 |
| PUMA | 465 | 6.61 / 9.58 | 154.05 / 59.81 |
| Maverick | 524 | 6.65 / 9.34* | 155.06 / 59.59* |
| ROSETTA | 777 | 8.15 / **9.00** | 154.05 / 59.81 |
| CacheMir | 880 | 7.14 / 9.57* | 154.05 / 59.81* |
| NEXUS | 1,552 | 10.17 / 9.65* | 154.05 / 59.81* |
| THOR | 1,555 | 10.18 / 9.59* | 154.05 / 59.81* |
| BumbleBee | 499 | 21.49 / 9.62 | 154.05 / 59.81 |
| GKM | 1,880 | 51.01 / 36.41 | **87.23** / 0.00 |

**Table 1.** Resource costs of one cold SDK request per case. RSS: peak resident
memory of the SDK process. CPU: client / summed named-provider CPU-seconds
through first response (SIGMA's provider counter spans process lifetime).
Network: client-facing / between-provider message bodies including setup,
in decimal MB. Zero between providers describes the topology. Asterisks mark
omitted evaluator costs. Bold marks the lowest observations with comparable
windows and coverage. Simultaneous worker memory and disk use on either side
were unmeasured in every case.

| SDK case | First | Full | Tok/s | Online / incl. setup |
| :--- | ---: | ---: | ---: | ---: |
| *Prepared baseline* | *5.28* | *10.53* | *0.190* | _**8.05** / 213.86_ |
| [SIGMA]{data-paper-rule=above} | 27.35 | 38.08 | 0.053 | 716.10 / 840.94 |
| FuseFSS | **5.20** | **10.43** | **0.192** | **8.05** / 213.86 |
| PUMA | 5.29 | 10.62 | 0.188 | **8.05** / 213.86 |
| Maverick | 5.38 | 10.70 | 0.187 | 8.01 / 214.65* |
| ROSETTA | 5.99 | 12.00 | 0.167 | **8.05** / 213.86 |
| CacheMir | 6.82 | 12.90 | 0.155 | 8.05 / 213.86* |
| NEXUS | 9.95 | 18.25 | 0.110 | 8.05 / 213.86* |
| THOR | 11.57 | 20.25 | 0.099 | 8.05 / 213.86* |
| BumbleBee | 17.27 | 25.50 | 0.078 | **8.05** / 213.86 |
| GKM | 76.06 | 76.79 | 0.026 | 44.52 / **87.23** |

**Table 2.** Response performance and covered traffic for the same requests.
First: seconds from online dispatch to first accepted text. Full: seconds
from request start to completion, including preparation. Tok/s: two accepted
tokens divided by full-request seconds; with output length fixed, this is a
restatement of full-request time. Last column: online /
setup-inclusive message-body traffic in decimal MB. Asterisks mark pairs
that omit evaluator traffic and are excluded from traffic comparisons.
Bold marks minimum latency or traffic and maximum throughput, including ties
at the precision shown.

:::

# 4 Interpretation and research directions

**A smaller client can require a faster link.** SIGMA alone recorded an SDK
peak below 256 MiB; the other ten fell between 256 MiB and 2 GiB. Of SIGMA's
716.10 MB online, 595.26 MB came from party keys. At a 40 Mbit/s client uplink, SIGMA's
657.30 MB of online uploads alone require at least 131 s, compared with
38.08 s for the entire loopback request. This floor excludes round-trip
waits, protocol overhead and competing traffic. A testable next step is to
reduce key-delivery bytes while preserving one-use material, then remeasure
the request. Tier qualification still needs whole-device client memory and
the simultaneous peak across workers.

**Including setup reverses the traffic comparison.** Prepared execution used
8.05 MB online but 213.86 MB including setup. GKM used more online (44.52 MB)
yet less overall (87.23 MB). GKM withholds text until whole-response
verification; the client waited 76.06 s from online dispatch to read it.
Report time to first *accepted* text and vary session length when comparing
setup-heavy and online-heavy methods.

**Small differences need replication and comparable protection.** FuseFSS
recorded the shortest request, but both it and PUMA finished within 0.11 s of
the baseline. One observation each cannot resolve a speedup, and both changed
operators inside the trusted client. The ledgers omit evaluator CPU and links
for Maverick, CacheMir, NEXUS and THOR; BumbleBee and ROSETTA perform their
encrypted operations inside the measured client. Meter every link and worker,
fix provider capacity and trust, and repeat timings across fresh processes and
prompt lengths. Evaluate quality separately on held-out tasks.

For idle-capacity deployment, the next comparison is against trusted local
execution and an equivalently trusted rental, at observed utilization and
prices. Independent hosts and asymmetric WAN links are needed to measure the
delay between operators that loopback omits. A useful improvement beats the best measured alternative within its
memory tier on cost per accepted response while meeting the same deadline,
quality and confidentiality requirements. The loopback runs identify what to
improve; they measure neither that price crossover nor WAN performance.

**Code and reproduction.** The PLLM source code is available at
<https://github.com/blairhudson/pllm>. In that repository,
`examples/papers/runnable/README.md` gives the checkpoint revision, cold-request
commands and mapping from SDK report fields to both tables.

# Appendix A. FuseFSS in the SDK

We illustrate FuseFSS because it had the shortest observed request (10.43 s,
Table 2); a single run does not establish a speed advantage. The listing
takes the pinned Qwen checkpoint as a PLLM `Model` and builds the cold request
target. The dealer and both rescale evaluators stay in the trusted client.

```python
from pllm import Deployment, ExecutionBudget, Experiment
from pllm.kernels import Cpu
from pllm.metrics import BenchmarkTarget, Scenario
from pllm.profiles import MaskedLinearCpu
from pllm.quantization import SymmetricPerRow

def fusefss_target(model):
    pipeline = MaskedLinearCpu(
        model, kernels=Cpu(threads=1),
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
        scenario=Scenario.cold(max_output_tokens=2),
        expected_input_tokens=4, expected_output_tokens=2,
    )
```

`examples/papers/runnable/fusefss.py` supplies the four prompt tokens,
executes this target and writes the benchmark report.

# References
