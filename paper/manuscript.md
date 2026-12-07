---
title: "PLLM: high-performance private LLM multi-party inference runtime for autonomous research"
description: "A runtime and full-request benchmark for comparing ten private inference adaptations with a prepared baseline."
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
  Private LLM inference lets a client delegate computation without disclosing its prompt, intermediate states or output to the providers, under stated trust assumptions. This could make idle consumer hardware useful for confidential workloads, but cheap remote compute offers little advantage if the client still needs a large machine or a fast link. We introduce PLLM, review ten published approaches and benchmark their adaptations against a prepared baseline on the same open-weight Qwen request. All eleven return the same two tokens. SIGMA has the lowest client memory peak (207 MiB) but sends 716 MB online. GKM sends the fewest setup-inclusive bytes on covered links (87 MB) but releases text only after verification, 76 seconds into the request. We are releasing PLLM and its source code so researchers can reproduce these findings and implement and compare new private inference methods on the same benchmark.
---

# 1 Private inference in PLLM

Private LLM inference is distributed inference with a confidentiality
requirement. Consider a law firm asking a model to summarize a privileged
memo. It wants to buy computation without giving the seller the memo, the
summary, or the ability to infer their contents from intermediate values.
Encrypting a connection protects the text in transit; a conventional inference
server still reads it. A private protocol must say what each provider, or
permitted coalition of providers, can learn throughout the request. Even the
token indices used to look up embeddings and the attention keys and values
retained between tokens can reveal content. Request length and timing may
remain visible. Here the model weights are public; the firm's data are not.

![Figure 1. One way to serve the firm's request. Before the request, Preparation supplies Inference with a one-use correction. During the request, only Inference handles masked values. The providers must not collude.](figures/prepared-topology.png)

Confidential computing offers a related route: the client can attest a trusted
execution environment (TEE) and entrust plaintext to code running inside it.
For example, Azure's confidential GPU offering extends protection from an AMD
EPYC CPU to an NVIDIA H100 [@azureconfidentialgpu]. A consumer device can have
security hardware without offering such an attested path for general GPU
computation. Cryptographic protocols offer a different basis for trust:
providers can compute on encrypted values or on shares that are individually
uninformative. In principle, this opens idle Apple M-series machines and
consumer GPUs to enterprise workloads whose owners cannot disclose the data
to the machine operators.

When is that capacity worth using? For a client that can run the same model
on trusted hardware, offloading must beat the cost of that alternative:
using its own machine or renting an acceptable GPU instance, for example at an
AWS spot or on-demand hourly rate. The comparison must include the work the
client still performs. It must also deliver an answer over the available
wide-area network (WAN) and preserve confidentiality under the actual provider
arrangement. A low hourly rate cannot compensate for an infeasible uplink or
for two nominally independent workers controlled by the same operator.

PLLM is a runtime for testing these choices on a complete request. *Prefill* processes
the prompt; *cached decode* feeds a selected token back through the model. We
exercise both, asking where each method puts the computation, who can see the
state, and which cost a new design would need to improve.

## 1.1 Trust and the prepared baseline

The client is trusted; public weights need no protection. Two workers can
multiply a private activation by public weights if each receives only one
random share. The prepared baseline moves one product offline. For a matrix
$W$ and fresh masks $r,s$, Preparation sends $Wr-s$ to Inference. Online,
Inference receives $x-r$ and returns $W(x-r)+(Wr-s)=Wx-s$. The client adds
$s$ in the same ring. The client retains attention, nonlinear work and the KV
cache. Preparation can remain idle online, but the first request still pays for
corrections and model delivery.

This baseline assumes authenticated confidential channels and two semi-honest
providers that follow the protocol and do not collude. Sizes, lengths and timing
remain visible. Running separate processes on one host measures their costs; it
does not demonstrate that independent operators hold their secrets.

## 1.2 From configuration to execution

![Figure 2. From an experiment specification to an accepted SDK response. Only admitted schedules proceed to execution.](figures/request-execution.png)

An immutable experiment names an operator, its permitted inputs and where it
executes. The compiler binds these choices to a schedule; unsupported
compositions are rejected. Changing a softmax inside the client and delegating
it to an encrypted evaluator are therefore different experiments, even if both
return the same token. For autonomous research this distinction matters: a
search can vary one placement or arithmetic rule, run the full SDK request,
and compare the resulting reports without silently substituting a clear
operator. A successful request establishes execution, not cryptographic review.

# 2 What to measure in private inference

**Confidentiality comes first.** Specify protected values, permitted
disclosures, who may collude, and whether the client can verify a reply.
Compare costs only among designs that meet the client's requirements.
Text equality on a short prompt tests the execution path. Numerical agreement
with a clear reference and quality on held-out tasks require different tests.

**Memory determines feasibility.** Measure the trusted client's resident
memory high-water mark in a fresh process. The client budgets are Low (256 MiB),
Medium (2 GiB) and High (16 GiB). A process above a ceiling rules that tier out;
a process below it does not establish a whole-device bound. On the remote side,
use the largest *simultaneous sum* across workers. Adding their individual peaks
can charge memory that was never in use together.

**CPU and disk locate the work.** CPU-seconds add across workers even when they
run concurrently; elapsed seconds measure the user's wait. Record the accounting
window on each side. Measure stored weights, preprocessing inventory and disk
I/O separately: moving a table can free client memory while duplicating storage
and reads across providers.

**Traffic depends on who pays and when.** Count directed bytes once per link.
Client-facing traffic matters on a constrained uplink; between-provider traffic
still costs the system. Separate startup and preparation from recurring online
transfers. Serialized bodies exclude transport headers and retransmissions.
Unobserved evaluator links are missing data, not zero-cost computation.
For WAN feasibility, also count sequential exchanges: a small reply can still
cost a full round trip before the next layer can start. Measure uplink and
downlink separately and test at the intended bandwidth and round-trip time.

**Latency ends at usable output.** First text measures interactivity from online
dispatch. Full-request time includes request preparation. Accepted tokens divided
by full-request seconds applies to streaming and buffered responses alike; it
is not the rate of decoding after the first token. Verification can postpone
release until the whole answer is available.

**Cost per accepted response is the economic test.** Add client compute and
storage costs, the price of all remote workers for their billed time, and
transfer charges; divide by the number of accepted responses. Use the same
workload, session length and service deadline for the trusted alternative.
CPU-seconds and bytes explain where a bill might arise; neither is a price.

# 3 Ten adaptations against the prepared baseline

## 3.1 What the ten papers contribute

The papers differ first in what they ask a provider to do. Some delegate
linear algebra and leave the client to check the answer. Others move
nonlinear functions to parties holding shares, or evaluate on ciphertexts
to avoid waiting for the client between layers. The distinctions matter most
on a small client or a long network path. Below, each account identifies the
source contribution and the narrower operation measured in PLLM.

**Verifiable delegation.** Gupta, Katz and Miers (GKM) split open-weight
inference across two non-colluding servers; material published by the model
owner lets the client verify their work [@gupta2026outsourcing]. Our GKM
request delegates fixed-point linear operations, keeps nonlinear state on
the client and gates release on whole-response verification. Maverick targets
matrix–vector products with pseudorandom input masks and a batch verification
protocol with transparent preprocessing [@merbaum2026maverick]. Our request
delegates the first layer's query, key and value projections and checks their
claims. The two rows therefore charge different amounts of verification.

**Computing on shares.** SIGMA uses function secret sharing (FSS): offline
keys let two online parties evaluate nonlinear functions such as SiLU on
masked inputs, with GPU acceleration in the source system [@gupta2024sigma].
Our two workers evaluate masked gated SiLU; the client keeps the remaining
decoder state. FuseFSS replaces bespoke protocols with a compiler that batches
comparisons and interval lookups for piecewise functions [@ma2026fusefss].
Our request exercises shared floor rescaling on 32 gated channels in the first
layer, with both evaluators inside the client. PUMA instead designs low-cost
approximations for three-party computation on replicated shares, including
softmax without retraining the model [@dong2023puma]. We measure its clipped
softmax in the client. Neither local substitution measures the original
system's network savings.

**Packing encrypted computation.** BumbleBee reduces communication in
two-party inference by packing matrix products into ciphertexts and using
specialized protocols for nonlinear activations [@lu2025bumblebee]. Our
client performs encrypted embedding lookup and repacking locally. NEXUS
targets one encrypted input and one encrypted result: it compresses
ciphertexts and folds packed slots to avoid intermediate client exchanges
[@zhang2025nexus]. THOR also avoids interaction, but organizes matrices by
diagonal and uses iterative approximations for nonlinear functions
[@moon2024thor]. For each we send its softmax approximation on one attention
head to a separate encrypted evaluator. Neither row measures a fully
non-interactive decoder.

**Reusing state during generation.** CacheMir packs encrypted attention keys
and values for reuse across tokens and chooses where to refresh ciphertexts
with that cache in mind [@yu2026cachemir]. Our evaluator retains an encrypted
cache slice across prefill and decode. ROSETTA targets a different decode
cost: it assigns nonlinear operators to approximate packed arithmetic (CKKS)
or segmented encrypted table lookups (TFHE) [@yu2026rosetta]. Our client
tests a reciprocal lookup in one head using integer homomorphic encryption
(BFV); it does not execute ROSETTA's scheme conversion. Such a substitution
can test the role of a lookup, but cannot establish the hybrid protocol's cost.

## 3.2 Workload

Each cold SDK process ran one request on an Apple M5, with single-threaded
numerical kernels, a cached Qwen2.5-0.5B-Instruct checkpoint, and no warmup.
The prompt `The quick brown fox` contains four tokens. Greedy selection produces
two tokens, exercising both prefill and cached decode. All eleven cases returned
` jumps over`; transfer audits recorded no plaintext prompts or token IDs sent
to workers. This audit cannot detect all possible disclosures.

The baseline is the unmodified `prepared` arm paired with PUMA's `clipped`
arm. Eight adaptations use prepared W8A8 (eight-bit weights and activations)
for the remaining linear layers. These and the control use SDK build
`c1597df820df`; GKM and SIGMA use `41730964f2a7`, with the same native binary.

## 3.3 Measurements

Table 1 shows the cost of reducing client memory: SIGMA had the smallest
client peak (207 MiB) and the most client-facing traffic (840.94 MB including
setup). Table 2 shows why bytes alone do not predict response time. GKM sent
the fewest bytes on covered links including setup (87.23 MB), yet released
its first text last (76.06 s).

::: {.column-tables}

| SDK case | RSS (MiB) | CPU (s) | Network (MB) |
| :--- | ---: | ---: | ---: |
| *Prepared baseline* | *463* | *6.48 / 9.55* | *154.05 / 59.81* |
| [SIGMA]{data-paper-rule=above} | **207** | 34.68 / 25.39 | 840.94 / **0.00** |
| FuseFSS | 465 | **6.46** / 9.43 | 154.05 / 59.81 |
| PUMA | 465 | 6.61 / 9.58 | 154.05 / 59.81 |
| Maverick | 524 | 6.65 / 9.34* | 155.06 / 59.59* |
| ROSETTA | 777 | 8.15 / **9.00** | 154.05 / 59.81 |
| CacheMir | 880 | 7.14 / 9.57* | 154.05 / 59.81* |
| NEXUS | 1,552 | 10.17 / 9.65* | 154.05 / 59.81* |
| THOR | 1,555 | 10.18 / 9.59* | 154.05 / 59.81* |
| BumbleBee | 499 | 21.49 / 9.62 | 154.05 / 59.81 |
| GKM | 1,880 | 51.01 / 36.41 | **87.23** / **0.00** |

**Table 1.** Resource costs of one cold SDK request per case. RSS: SDK process peak. CPU: client /
named remote roles through first response (SIGMA uses provider lifetime).
Network: client-facing / between-provider message bodies, including setup.
An asterisk marks omitted evaluator CPU and links. Simultaneous remote RSS
and disk use on either side are unmeasured for every row. Bold marks the best
reported values, excluding incomplete evaluator counters.

| SDK case | First | Full | Tok/s | Online / total |
| :--- | ---: | ---: | ---: | ---: |
| *Prepared baseline* | *5.28* | *10.53* | *0.190* | _**8.05** / 213.86_ |
| [SIGMA]{data-paper-rule=above} | 27.35 | 38.08 | 0.053 | 716.10 / 840.94 |
| FuseFSS | **5.20** | **10.43** | **0.192** | **8.05** / 213.86 |
| PUMA | 5.29 | 10.62 | 0.188 | **8.05** / 213.86 |
| Maverick | 5.38 | 10.70 | 0.187 | 8.01 / 214.65 |
| ROSETTA | 5.99 | 12.00 | 0.167 | **8.05** / 213.86 |
| CacheMir | 6.82 | 12.90 | 0.155 | 8.05 / 213.86 |
| NEXUS | 9.95 | 18.25 | 0.110 | 8.05 / 213.86 |
| THOR | 11.57 | 20.25 | 0.099 | 8.05 / 213.86 |
| BumbleBee | 17.27 | 25.50 | 0.078 | **8.05** / 213.86 |
| GKM | 76.06 | 76.79 | 0.026 | 44.52 / **87.23** |

**Table 2.** Response performance and covered traffic for the same requests.
First and full: seconds to first text and to request completion, respectively.
Tok/s: accepted tokens per full-request second. Traffic: decimal MB.
Bold marks the best observations, including ties at the precision shown.
Traffic comparisons exclude the four incomplete ledgers in Table 1.

:::

# 4 Interpretation and research directions

**A smaller client can require a faster link.** SIGMA alone recorded an SDK
peak below 256 MiB; the other ten fell between 256 MiB and 2 GiB. Of SIGMA's
716.10 MB online, 595.26 MB came from party keys. For this placement, reducing
key delivery under the same one-use rules matters more than shaving a few
milliseconds from a local operator. At a 40 Mbit/s client uplink, SIGMA's
657.30 MB of online uploads alone require at least 131 s, compared with
38.08 s for the entire loopback request. This transfer bound excludes network
delays. Whole-client and simultaneous remote peaks
are needed before recommending a deployment tier.

**The best traffic result changes with the clock.** Prepared execution used
8.05 MB online but 213.86 MB including setup. GKM used more online (44.52 MB)
yet less overall (87.23 MB). Its first text arrived at 76.06 s, near request
completion: a verified result has a different release condition. Studies should
report time to first *accepted* text and vary session length before choosing
between setup-heavy and online-heavy methods.

**Small differences need replication and comparable protection.** FuseFSS
recorded the shortest request, but both it and PUMA finished within 0.11 s of
the baseline. One observation each cannot resolve a speedup, and both changed
operators inside the trusted client. The encrypted cases omit an evaluator
from their traffic accounts. Future comparisons should meter every link and
worker, fix provider capacity and trust, then repeat across fresh processes,
prompt lengths and held-out tasks. Within each feasible client tier, the target
is a faster accepted response at a known cost to *both* client and providers.

For idle-capacity deployment, the next comparison is against trusted local
execution and an equivalently trusted rental, at observed utilization and
prices. Repeat each eligible design on independent hosts with asymmetric WAN
links. A useful improvement beats the best measured alternative within its
memory tier on cost per accepted response while meeting the same deadline,
quality and confidentiality requirements. The loopback runs identify what to
improve; they measure neither that price crossover nor WAN performance.

**Code and reproduction.** The PLLM source code is available at
<https://github.com/blairhudson/pllm>. In that repository,
`examples/papers/runnable/README.md` gives the checkpoint revision, cold-request
commands and mapping from SDK report fields to both tables. The measurements compare the tested
adaptations; they do not establish a state-of-the-art source system.

# Appendix A. FuseFSS in the SDK

FuseFSS had the shortest measured request in Table 2 (10.43 s). The listing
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
