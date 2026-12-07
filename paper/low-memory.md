---
title: "Tied Vocabulary Offload for Private LLM Inference"
description: "Moving lookup and scoring off the client saves an initial table transfer but adds traffic for each generated token."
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
  A tied language model uses one vocabulary matrix twice: to read the embedding of a private token and to score every possible next token. Moving only the read leaves the client holding the matrix for scoring. Tied Vocabulary Offload (TVO) assigns both operations to two non-colluding workers, each with a full copy of the public table, while preserving the prepared decoder and full-vocabulary sampling. In a paired Qwen request with two output tokens and the checkpoint already available, TVO reduced peak SDK-process memory from 462 to 210 MiB and setup-inclusive traffic on measured links from 213.86 to 79.58 MB, but added 2.02 s. In one 16-request session per placement, TVO saved 136.74 MB at startup. Its cumulative traffic first exceeded local placement at request 14, and its process peak reached 311 MiB over the session. Measure memory over the intended session; if both placements fit, compare the avoided client download with the recurring score traffic.
---

# 1 Introduction

In a tied decoder, the input embedding and output classifier share public
weights. Their inputs are private: the token index reveals text, and the final
hidden vector encodes the preceding context. A client can keep both operations
local after downloading the weights once. A short session may not amortize
that transfer; a small client may lack the memory to keep the table. When
does avoiding the download justify receiving two score shares per vocabulary
entry at every output step?

The PLLM framework paper defines the prepared baseline and the full-request
metrics we use to evaluate vocabulary placement [@hudson2026pllmframework].
Each TVO vocabulary worker holds a complete copy of the same immutable
quantized matrix and uses it for both lookup and scoring. Decoder-body
execution, the client's key–value (KV) cache and sampling remain unchanged.
Distributed point functions (DPFs) for private reads and additive
sharing for public linear maps are prior techniques [@boyle2015fss;
@lin2024fastquery; @gupta2026outsourcing]. The contribution is coupling the two
ends of a tied quantized decoder and measuring both the saved download and the
recurring cost. The deployment needs two vocabulary workers in addition to
Preparation and Inference.

![Figure 1. TVO keeps the prepared decoder and replicates the tied table on two vocabulary workers. Each receives one DPF key for lookup or one additive share of the hidden vector for scoring. The client combines their replies. Preparation and Inference must not collude; the vocabulary workers must not collude with each other.](figures/tvo-topology.png)

# 2 Execution and protection

**Private read.** The client encodes a function that selects one vocabulary
row into two DPF keys; neither key alone reveals which row. Each worker
receives one key, scans its table and returns one masked embedding record.
Combining the replies by XOR recovers the selected quantized row and its scale bits.

**Scoring.** The client masks each coordinate of the final quantized hidden
vector $h$ modulo $2^{32}$. It sends a fresh uniform vector $a$ to one worker
and $h-a$ to the other. Each worker multiplies its share by the tied table
$W$ and returns a score share for every vocabulary entry. The replies sum to
$Wh$ modulo $2^{32}$. A public bound on the signed scores permits narrower
residues when reconstruction is unique; the workers can reply in parallel.
Admission binds the weights, scales, schedule and reply encoding. The client
reconstructs each logit in the local head's float32 operation order and samples
locally. With identical initial state, sampling randomness and arithmetic,
the selected token and next cache update match local placement.

**Trust.** The client trusts its own machine. A static coalition of providers
that follow the protocol but pool what they observe
may contain one body provider (Preparation or Inference) and one vocabulary
worker, but never both members of either pair. Privacy assumes confidential
authenticated channels, single-key privacy of the concrete DPF, pseudorandom
body masks and independent fresh randomness across roles. Retries require
fresh private material. Lengths, message sizes and shapes are public. The
privacy argument excludes timing leakage, malicious deviations and later
compromise. Loopback processes measure work but do not establish independent
custody.

# 3 What does offload buy?

**First response.** We ran one cold request each with the local table and
with TVO. The Qwen2.5-0.5B-Instruct checkpoint was already available; both
requests took four prompt tokens and returned the same two greedy output
tokens, ` jumps over`. TVO reduced the SDK-process peak from 462 to 210 MiB,
below the 256 MiB process budget. Including setup, traffic on measured
links fell from 213.86 to 79.58 MB. This avoids delivery to the client; it
does not include distributing the checkpoint to two unprovisioned workers.
Online traffic rose from 8.05 to 10.51 MB, and the request took 2.02 s longer.
The paired run compares the complete configurations and does not bound
whole-device memory.

**Repeated requests.** We ran one persistent session per placement, each in
a fresh SDK process with the checkpoint present and startup charged once.
Each session served 16 requests with the same four input tokens and eight
output tokens; all 32 responses had the same text digest. Table 1 counts
directed message bodies on covered links in decimal MB.

::: {.column-tables}

| Requests | Output tokens | Local (MB) | TVO (MB) |
| :--- | ---: | ---: | ---: |
| 0 | 0 | 205.81 | 69.07 |
| 4 | 32 | 277.72 | 180.26 |
| 13 | 104 | 559.18 | 550.11 |
| 14 | 112 | 577.16 | 577.91 |
| 16 | 128 | 672.95 | 693.34 |

**Table 1.** Cumulative message-body traffic on measured links. Row 0 is
startup before the first request. Request 14 is the first endpoint at which
TVO had higher cumulative traffic than local placement. The crossing was
measured at request endpoints, not at individual tokens.

:::

TVO's 136.74 MB startup saving offsets about 13.9 eight-token requests at
9.82 MB extra per request. TVO was 9.07 MB ahead after request 13 and
0.75 MB behind after request 14. Three additional two-request sessions per
placement reproduced cumulative totals of 241.77 MB locally and 124.67 MB
with TVO. Only one session per placement reached the crossing.

Peak SDK memory over the session was 492 MiB locally and 311 MiB with TVO;
neither placement stayed within 256 MiB. Median full-request time was
25.04 s locally and 27.31 s with TVO; median first text from online dispatch
was 4.99 s and 7.07 s, respectively. Summed CPU time of the measured providers
through process exit increased from 49.09 to 57.27 CPU-seconds. Each added
worker peaked at 465 MiB; these peaks need not coincide. Disk I/O and the
simultaneous peak of aggregate worker memory are unknown.

**Longer responses.** With the checkpoint already present, we ran three
fresh clients per configuration on a 150-token prompt, pacing the shared
access link at 100 Mbit/s down and 40 Mbit/s up. Table 2 counts directed
TCP-stream bytes; its totals are not directly comparable to the message
bodies in Table 1. The configurations agreed on the checked logits, active
KV-cache entries and selected tokens. Agreement on these values does not
establish accuracy on other inputs or quality on representative tasks.

::: {.column-tables}

| Output tokens | Placement | MB | Seconds | Tok/s | MiB |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 8 | Local table | 478.65 | 98.96 | 4.92 | 234.20 |
| 8 | TVO | 365.22 | 75.03 | 3.31 | 224.13 |
| 32 | Local table | 536.30 | 106.50 | 4.94 | 218.81 |
| 32 | TVO | 445.96 | 84.32 | 3.32 | 230.69 |
| 64 | Local table | 613.15 | 124.07 | 4.80 | 235.11 |
| 64 | TVO | 553.61 | 105.28 | 3.26 | 230.56 |

**Table 2.** Cold requests with the checkpoint present and a paced access
link. TCP-stream traffic (MB), full-request time (seconds) and subsequent
decode rate (tok/s, measured after first output) are medians. Memory (MiB)
is the largest complete-client peak across three replicates. TVO uses
parallel compact score replies. Each output length is a separate cold workload.

:::

![Figure 2. Client memory and TCP-stream traffic for individual cold requests. Alongside the local table and parallel compact TVO of Table 2, the serial variant shows TVO with sequential, full-width 32-bit score replies. Each panel uses the same link pacing at a different output length. The dashed line marks the 256 MiB client-memory budget.](figures/low-memory-history.png)

# 4 When to keep the table

TVO saved 23.7% of TCP-stream bytes at eight outputs and 9.7% at 64. It
completed these cold requests sooner overall despite later first text from
online dispatch and slower subsequent decode. At 32 outputs, keeping the
table local gave the smaller client peak: 218.81 MiB versus 230.69 MiB with
TVO. Removing the table does not guarantee a smaller process peak.

Measure both placements' peak memory over the intended session. If both fit,
keep the table when the expected recurring score traffic exceeds the download
avoided by offloading. If the client already retains a usable table, there
is no initial transfer for TVO to avoid. Repeat the long sessions to measure
variation in the crossing before varying prompt length, link speed or worker
capacity.

An economic comparison must price the two added workers and the client's
remaining work against local placement. Pacing limits bandwidth without
reproducing Internet round-trip delays; loopback does not test operator
independence. TVO reduced cold traffic against its paired local-table baseline.
These measurements establish neither a lower bill nor an advantage over other
private inference protocols.

**Reproduction.** The `boundary` arm of `examples/benchmarks/qwen_paper_sdk.py`
defines the short comparison and persistent-session workloads. The session
reports are `boundary-session-16x8.json` and `boundary-repeat-2x8.json` in
`docs/evidence/framework-study/`. The cold length study and its replay commands are
recorded in `docs/research/private-boundary-decode-followup.md`.

# Appendix A. Tied Vocabulary Offload in the SDK

The input `prepared` is the baseline PLLM `Experiment` with a local vocabulary
table. The SDK change below assigns private lookup and full-head scoring to
the same two workers. Both placements use the same model, prepared decoder,
local deployment environment and request budget; TVO adds the vocabulary-worker pair.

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
