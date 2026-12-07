---
title: "Tied Vocabulary Offload for Private LLM Inference"
description: "When moving private lookup and full-vocabulary scoring to two workers saves traffic, and when repeated decoding spends that saving."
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
pdf: "low-memory.pdf"
source: "low-memory-source.zip"
arxiv: "low-memory-arxiv-source.zip"
abstract: |
  A tied language model uses one vocabulary matrix twice: to read the embedding of a private token and to score every possible next token. Moving only the read leaves the client holding the matrix for scoring. Tied Vocabulary Offload (TVO) moves both operations to the same two additional workers while preserving the prepared decoder and full-vocabulary sampling. In a paired two-token Qwen request, TVO reduced client peak memory from 462 to 210 MiB and setup-inclusive message traffic from 213.86 to 79.58 MB, but added 2.02 seconds. In a persistent session, avoiding the initial download saved 136.74 MB; repeated eight-token requests exhausted that saving at the fourteenth completed request. The choice depends on how often the client can reuse its table and how much memory it has to keep it.
---

# 1 Introduction

In a tied decoder, the input embedding and output classifier share public
weights. Their inputs are private: the token index reveals text, and the final
hidden vector encodes the preceding context. A client can keep both operations
local after downloading the weights once. For a short session or a small client,
that download can dominate the cost of the first answer. For a long session it
may be cheaper than sending a full set of scores for every token. This is a
practical question for an enterprise buying idle compute: can it avoid
provisioning memory on its trusted client without moving the bottleneck to
the client's network link?

The PLLM framework paper defines the prepared baseline and the full-request
metrics we use to evaluate vocabulary placement [@hudson2026pllmframework].
TVO changes where the baseline stores and uses the vocabulary table. Two workers each
hold one immutable vocabulary matrix for both operations. The prepared decoder
body, attention, nonlinear operations, client KV cache and sampler remain
unchanged. Distributed point functions (DPFs) for private reads and additive
sharing for public linear maps are prior techniques [@boyle2015fss;
@lin2024fastquery; @gupta2026outsourcing]. The contribution is coupling the two
ends of a tied quantized decoder and measuring both the saved download and the
recurring cost. Unlike a design that delegates the body to the same pair, TVO
adds two workers to the prepared body.

![Figure 1. TVO keeps the prepared decoder and puts a copy of the tied table on each vocabulary worker. For lookup, each gets one private query key; for scoring, one hidden-state share. The client combines their replies. Neither pair of providers may collude.](figures/tvo-topology.png)

# 2 Execution and protection

**Private read.** The client splits the point function for a token into two DPF
keys. Each worker receives one key, scans its table, and returns one masked
embedding record. Combining the replies by XOR gives the selected quantized
row and its scale bits. Neither worker receives the clear index.

**Full head.** For the final quantized hidden vector $h$, the client draws a
fresh uniform 32-bit ring vector $a$ and sends $a$ and $h-a$ to different
workers. Their products sum to $Wh$ modulo $2^{32}$. Parallel replies can use
narrower residues only when a public signed bound guarantees unique centered
reconstruction. The client rebuilds every score in reference float32 operation
order and samples locally. Admission binds the tied weights, scales, schedule
and codec; a failed or retried request cannot reuse private material. With the
same initial state, RNG and exact quantized operations, each selected token
and the next cache update match the local-table computation.

**Trust.** The client trusts its own machine. A static semi-honest coalition
may contain one body provider (Preparation or Inference) and one vocabulary
worker, but never both members of either pair. Privacy assumes confidential
authenticated channels, single-key privacy of the concrete DPF, pseudorandom
body masks and independent fresh randomness across roles. Lengths and message
geometry are public. This argument covers untimed execution; it does not cover
timing, malicious replies or later compromise. Loopback processes measure work
but do not establish independent custody.

# 3 What does offload buy?

**First response.** A paired cold SDK run used the same Qwen2.5-0.5B-Instruct
checkpoint, four prompt tokens and two greedy output tokens in each arm. Both
returned ` jumps over`. TVO reduced the SDK peak from 462 to 210 MiB, crossing
the 256 MiB process threshold. Covered traffic including setup fell from
213.86 to 79.58 MB, while online traffic rose from 8.05 to 10.51 MB and the
request took 2.02 s longer. This single observation isolates placement against
the paired prepared baseline; it does not establish a whole-device limit.

**Repeated requests.** Each arm then had its own fresh SDK process with the
checkpoint present. Startup was charged once. Each request used the same four
input tokens and produced eight tokens; all 32 responses had the same text
digest. Table 1 counts directed message bodies on covered links, in decimal MB.

::: {.column-tables}

| Requests | Output tokens | Local (MB) | TVO (MB) |
| :--- | ---: | ---: | ---: |
| 0 | 0 | 205.81 | 69.07 |
| 4 | 32 | 277.72 | 180.26 |
| 13 | 104 | 559.18 | 550.11 |
| 14 | 112 | 577.16 | 577.91 |
| 16 | 128 | 672.95 | 693.34 |

**Table 1.** Cumulative session traffic. Request 14 is the first observed
endpoint at which TVO has sent more. No individual token crossing was measured.

:::

TVO saved 136.74 MB at startup but added about 9.82 MB per eight-token
request. Median request time increased from 25.04 to 27.31 s; median first
text from online dispatch rose from 4.99 to 7.07 s. The SDK peaks were 492
and 311 MiB respectively: neither arm met the 256 MiB threshold throughout
this session. Named provider CPU through exit increased from 49.09 to 57.27
CPU-seconds. Each added worker individually peaked at 465 MiB; those peaks
need not coincide. Disk I/O and simultaneous aggregate remote RSS are unknown.
Three further fresh processes per arm each ran two eight-token requests; all
recorded 241.77 MB local and 124.67 MB with TVO at that endpoint. This repeats
the early saving. Only one session per arm reached request 14.

**Longer responses.** A separate source-present experiment used 150 input
tokens, three fresh clients per configuration and shared 100/40 Mbps access
pacing. Table 2 counts directed TCP-stream bytes rather than message bodies.
Within each workload, configurations agreed on checked logits, active KV
and output selections. This checks exact execution on these inputs, not
representative task quality.

::: {.column-tables}

| Tokens | Placement | MB | Seconds | Tok/s | MiB |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 8 | Local table | 478.65 | 98.96 | 4.92 | 234.20 |
| 8 | TVO | 365.22 | 75.03 | 3.31 | 224.13 |
| 32 | Local table | 536.30 | 106.50 | 4.94 | 218.81 |
| 32 | TVO | 445.96 | 84.32 | 3.32 | 230.69 |
| 64 | Local table | 613.15 | 124.07 | 4.80 | 235.11 |
| 64 | TVO | 553.61 | 105.28 | 3.26 | 230.56 |

**Table 2.** Retained source-present cohorts. Tokens are output tokens.
TCP traffic (MB), request time (seconds) and decode rate (tok/s) are medians.
Memory (MiB) is the largest client-process peak. TVO uses parallel
compact replies. Each length is a separate cold workload, not a session extension.

:::

![Figure 2. Client memory and TCP-stream traffic for individual cold requests (same recorded build, different private salts). Each panel shows one output length under the same access pacing. The dashed line marks 256 MiB.](figures/low-memory-history.png)

# 4 When to keep the table

TVO saved 23.7% of TCP-stream bytes at eight outputs and 9.7% at 64. Removing
the download shortened these cold requests even though first text arrived later
and subsequent tokens decoded more slowly. At 32 outputs the local arm actually
had the smaller client peak. Moving a large weight is not a guarantee about
the peak of the entire process.

The deployment decision has two steps. First measure whether the client can
keep the local table for the intended session. If both placements fit, compare
the one-time delivery saving with the extra cost per generated token at the
expected session length. A persistent local copy changes that comparison from
the first request. Replicating the crossing across prompt lengths, link speeds
and provider budgets would make this rule useful beyond the measured host.
For a deployment decision, price the two added workers and the client's
remaining work against keeping the table on trusted hardware. The paced link
tests bandwidth pressure, not Internet round-trip delays or independence of
the operators. The present evidence supports a win over the paired baseline
for cold traffic; it establishes neither a lower bill nor superiority over
other private inference protocols.

**Reproduction.** The `boundary` arm of `examples/benchmarks/qwen_paper_sdk.py`
defines the short comparison and persistent-session workloads. The ordinary
reports `boundary-session-16x8.json` and `boundary-repeat-2x8.json` retain
the session observations. The cold length study and its replay commands are
recorded in `docs/research/private-boundary-decode-followup.md`.

# Appendix A. Tied Vocabulary Offload in the SDK

The input `prepared` is the baseline PLLM `Experiment` with a local vocabulary
table. The SDK change below assigns private lookup and full-head scoring to
the same two workers. Both arms use the same model, decoder components,
deployment and request budget.

```python
from pllm.profiles import MaskedLinearCpu
from pllm.roles import (
    PreparedBoundaryRoles, PrivateLookupAndFullHead,
)

def tied_vocabulary_offload(prepared):
    body = prepared.pipeline
    pipeline = MaskedLinearCpu(
        body.model, **body.components,
        boundary=PrivateLookupAndFullHead(),
        topology=PreparedBoundaryRoles(),
    )
    return prepared.with_params(
        name="coupled-boundary", pipeline=pipeline,
    )
```

The `boundary` arm of `examples/benchmarks/qwen_paper_sdk.py` runs the
original and modified experiments on identical prompt tokens. Use one request
with two output tokens for the first-response comparison, or 16 requests with
eight output tokens each for Table 1.

# References
