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
  Which private inference method should a memory-limited client use? The answer depends on what the providers learn, how much work stays on the client, and when an application may use the result. PLLM binds these choices to an executable decoder and measures complete requests. We compare ten adaptations of published techniques with a prepared baseline on the same open-weight Qwen checkpoint. All eleven requests return the same two tokens. SIGMA has the lowest SDK memory peak (207 MiB) but sends 716 MB online. GKM has the lowest setup-inclusive traffic on covered links (87 MB) but releases text only after verification, 76 seconds into the request. These are leaders on particular measurements of the adaptations; different protection boundaries and missing evaluator counters preclude a ranking of the source systems.
---

# 1 Private inference in PLLM

A client wants providers to run an open-weight language model without learning
its prompt or response. Protecting only the original text is insufficient:
token IDs, intermediate activations and the attention keys and values saved
for the next token can also reveal it. *Prefill* processes the prompt; *cached
decode* feeds a selected token back through the model. A useful benchmark must
exercise both phases and say which party sees each value.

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

    Specification
      Model + components + provider roles + workload budget
          |
    Compilation and admission
      Bind checkpoint, arithmetic, stage placement and state
          |
    SDK response
      Prefill -> select -> cached decode -> accept output

An immutable experiment names an operator, its permitted inputs and where it
executes. The compiler binds these choices to a schedule; unsupported
compositions are rejected. Changing a softmax inside the client and delegating
it to an encrypted evaluator are therefore different experiments, even if both
return the same token. For autonomous research this distinction matters: a
search can vary one placement or arithmetic rule, run the full SDK request,
and compare the resulting reports without silently substituting a clear
operator. A successful request establishes execution, not cryptographic review.

# 2 What to measure in private inference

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

**Latency ends at usable output.** First text measures interactivity from online
dispatch. Full-request time includes request preparation. Accepted tokens divided
by full-request seconds applies to streaming and buffered responses alike; it
is not the rate of decoding after the first token. Verification can postpone
release until the whole answer is available.

**Protection and quality determine eligibility.** Before comparing two costs,
match the trust model, permitted disclosures, arithmetic and acceptance rule.
Text equality on a short prompt tests the execution path. Numerical agreement
with a clear reference and quality on held-out tasks require different tests.

# 3 Ten adaptations against the prepared baseline

## 3.1 Workload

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

## 3.2 What each adaptation executes

**Two online workers.** GKM delegates Q11 linear arithmetic over a 64-bit ring;
the client keeps clear nonlinear state and verifies the entire response before
release [@gupta2026outsourcing]. SIGMA evaluates masked-wire gated SiLU with
party keys at two workers; the remaining decoder state stays with the client
[@gupta2024sigma].

**Client-side operators.** FuseFSS applies shared floor rescaling on 32 gated
channels in layer zero; its evaluators run inside the client [@ma2026fusefss].
PUMA changes the client's softmax to its clipped approximation, without
replicated execution [@dong2023puma]. BumbleBee evaluates encrypted embedding
lookup and repacking locally [@lu2025bumblebee]. ROSETTA evaluates a BFV
reciprocal lookup in one head, without the source system's full scheme
conversion [@yu2026rosetta].

**Separate evaluators.** Maverick delegates the first layer's query, key and
value projections and checks each returned claim [@merbaum2026maverick].
NEXUS and THOR evaluate different encrypted softmax approximations on one
head [@zhang2025nexus; @moon2024thor]. CacheMir retains an encrypted slice of
the KV cache across prefill and decode [@yu2026cachemir]. The three CKKS
adaptations leave decryption keys with the client.

## 3.3 Measurements

| SDK case | SDK RSS (MiB) | CPU (s) | Network (MB) |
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

**Table 1.** Resource costs of one cold SDK request per case. CPU: client /
named remote roles through first response (SIGMA uses provider lifetime).
Network: client-facing / between-provider message bodies, including setup.
An asterisk marks omitted evaluator CPU and links. Simultaneous remote RSS
and disk use on either side are unmeasured for every row. Bold marks the best
reported values, excluding incomplete evaluator counters.

| SDK case | First text (s) | Request (s) | Accepted tok/s | Online / total (MB) |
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
Bold marks the best observations, including ties at the precision shown.
Traffic comparisons exclude the four incomplete ledgers in Table 1.

# 4 Interpretation and research directions

**A smaller client can require a faster link.** SIGMA alone recorded an SDK
peak below 256 MiB; the other ten fell between 256 MiB and 2 GiB. Of SIGMA's
716.10 MB online, 595.26 MB came from party keys. For this placement, reducing
key delivery under the same one-use rules matters more than shaving a few
milliseconds from a local operator. Whole-client and simultaneous remote peaks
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

**Reproduction.** The pinned checkpoint, cold-request commands and mapping
from ordinary SDK report fields to both tables are in
`examples/papers/runnable/README.md`. The measurements compare the tested
adaptations; they do not establish a state-of-the-art source system.

# References
