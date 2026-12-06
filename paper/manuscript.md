---
title: "PLLM: high-performance private LLM multi-party inference runtime for autonomous research"
description: "PLLM compares a baseline, ten private inference adaptations, and its own vocabulary-boundary design on one open-weight workload."
author:
  - "Blair Hudson"
affiliation: "deployscience labs"
email: "blair@deployscience.com"
date: "6 December 2026"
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
  Private language model inference lets a client use remote computation while keeping prompts and responses private under stated security assumptions. PLLM studies how far computation and storage can move off the client, then compares client and aggregate remote costs within each client-memory tier. We compare a prepared baseline, ten adaptations of published techniques, and PLLM's own vocabulary-boundary design on full SDK requests using the same open-weight Qwen checkpoint. Compared with the baseline, the vocabulary-boundary design cuts SDK peak memory from 462 to 210 MiB and setup-inclusive client-facing traffic from 154.05 to 19.77 MB, while increasing remote CPU from 9.28 to 12.79 seconds. SIGMA also fits within 256 MiB but sends 716 MB online on covered links. The results identify costs to reduce within each tier and show why complete remote memory, disk, and link measurements are needed to assess offload.
---

*This manuscript is a draft.*

# 1 Private inference in PLLM

An application can use an open-weight language model without giving its input
text to the parties that perform remote computation. The weights are public in
this study. The prompt and response are private. A token is a vocabulary item
that represents part of the text. Token IDs and internal values also need
protection because they can carry information about that text.

The model processes the prompt during *prefill* and saves attention keys and
values in a *KV cache*. During *decode*, each selected token becomes the next
input, and the model updates that cache. Private generation must explain who can
see each value during both phases. Recent reviews identify comparison and
reproducibility as open problems [@chen2026sok; @das2026comparability;
@albadawi2026sok; @kei2026sok].

We contribute a common execution and measurement interface, a
coupled vocabulary-boundary design, and a full-request comparison of that
design with a prepared baseline and ten adaptations.
The comparison fixes the checkpoint and request. It records differences in
arithmetic, privacy boundaries, and acceptance rules.

Our research has two steps. First, move model work and storage off the client
to reach a smaller client memory tier. Then improve the performance of the
client and its remote providers within that tier.

## 1.1 How a private request works

The trusted client holds plaintext. A provider can compute on *secret shares*,
which are parts that the protocol can combine to recover a value. A provider
can also compute on ciphertext without access to the decryption key. These
methods leave different amounts of work and clear decoder state at the client.

In two-worker execution, the client sends fresh shares $a$ and $x-a$ of an
encoded activation $x$ to separate workers. With public weights $W$, the client
adds their products to recover $Wx$. Each worker computes a product. The workers
must not combine their shares.

Prepared execution moves one product before the online phase. Preparation sends
$Wr-s$ to Inference, where $r$ and $s$ are fresh masks. The client sends $x-r$
online. It adds $s$ to the result to recover $Wx$. Preparation stays idle online,
but its work still costs time, CPU, memory, and communication.

The prepared baseline assumes a trusted client, confidential authenticated
links, and at most one semi-honest provider under static corruption. A semi-honest
provider follows the protocol but examines the data it receives. Geometry,
lengths, message sizes, access patterns, and timing remain visible. Separate
processes on one host do not demonstrate independent operation.

## 1.2 From configuration to execution

An immutable `Experiment` specifies the model, components, provider roles, and
workload budget. The compiler binds the checkpoint, arithmetic, decoder schedule,
and state to a supported execution plan. Admission checks the stated resource
limits. PLLM rejects an unsupported composition without a silent fallback.

    Specification
      Model + Pipeline + Deployment + Budget
          |
    Compilation and binding
      Decoder representation -> validated stages and role placement
          |
    Execution (prepared placement)
      Trusted Client <-> Inference
      Preparation supplies one-use corrections before online work
      Acceptance and retirement obey the selected method
          |
    Benchmark record
      Configuration + workload + environment + measurements

**Figure 1.** From experiment configuration to benchmark report. In the prepared
baseline, the client keeps clear nonlinear computation and decoder state.

Python controls the experiment and role lifecycles. Rust supplies schedules,
kernels, and bounded message formats. Model adapters describe prefill and decode
with a shared representation. A schedule records who computes each value and
where state goes next. The runtime retires one-use material to prevent reuse.
Retirement does not prove secure erasure.

For example, `MlpPrefillTiling` splits some prefill operations into smaller
groups without changing the calculation. The compiler checks which operations
use the intermediate values. An installed-wheel test suite passes 29 tests,
with 29,592 byte-equal logits and active KV values on generated fixtures. The
[implementation evidence](https://github.com/blairhudson/pllm/blob/main/paper/IMPLEMENTATION-EVIDENCE.md)
records those tests separately from model-quality checks.

# 2 What to measure in private inference

A request trades client work for protected computation, extra data, and setup.
We track memory, CPU, disk, and network separately for the client and for all
remote roles combined, including Preparation and any auxiliary evaluator.
The [research objectives](https://pllm.run/research/problems/) give the
serving questions behind these measurements.
Latency and throughput show what those resource costs buy the user.
A faster operation can still give a slower response if it adds a conversion,
more messages, or a final verification step. Each measurement needs a window
and a list of the roles or links it covers.

**First accepted text** measures the wait from online dispatch to usable output.
It includes any verification that must finish before the first text appears.
**Full-request time** starts at request setup and ends at completion. It captures
setup that first-text time omits. The wider benchmark lifecycle also includes
provider startup and cleanup.

**Accepted throughput** divides accepted tokens by full-request time. This
measure applies to both streaming and buffered responses. At a fixed output
length it is another expression of request time. **Streaming decode rate**
measures the pace after the first exposed token. With two tokens it describes
one interval, and a buffered release does not supply this measure.

**Peak resident set size (RSS)** measures the greatest observed memory in the
stated process scope. Moving work off the client can reduce device memory while
increasing remote memory. Aggregate remote RSS is the largest simultaneous
sum across the remote roles. Adding independent process peaks cannot give that
result. Report accelerator memory separately.

The tiers are nested: Low allows 256 MiB, Medium allows 2 GiB, and High
allows 16 GiB. Tier eligibility uses the largest observed whole-client peak
across fresh replicates, including any serving helpers. Within a tier, improvement
means better end-to-end performance under comparable protection and resource
budgets.

**CPU time** measures work that wall time can hide when processes operate in
parallel. Client CPU captures packing, cryptography, and decoder work left on the
device. Remote CPU sums work across providers, including model loading,
preparation, and verification where they occur, over the declared lifecycle.

**Disk** measures what each side must provision for weights, bundles, cached
state, and temporary material. Report peak stored bytes and bytes read and
written separately, including duplicated copies across remote hosts. Paging can
buy a smaller memory tier at the cost of storage traffic and latency.

**Network** measures pressure on the device's access link and providers' links.
Report client upload and download and traffic between remote roles separately.
Total directed traffic counts each transfer once; remote endpoints also carry
the client-facing traffic, so adding both endpoints would double-count it.
Separate cold setup from online traffic, and fixed setup and prefill from
output-dependent cost when attribution permits. Message rounds matter on
high-delay links. Message bodies exclude transport headers and retransmissions.

**Correctness and protection** determine which costs can be compared. Report
what each provider sees, who holds the keys, and whether the client verifies
results. An audit of plaintext transfers does not prove privacy. Output agreement
on one prompt checks execution. Exact decoder state, numerical error against a
reference, and quality across different prompts answer separate questions.

# 3 Twelve SDK cases on one workload

## 3.1 Request and comparison scope

Each case sends a full SDK request to Qwen2.5-0.5B-Instruct at the same checkpoint
revision. The public test prompt, `The quick brown fox`, has four tokens.
The SDK selects two tokens greedily. The first selected token supplies the input
for cached decode. Both tables use full SDK requests.

Each case uses a fresh process, an existing checkpoint cache, and single-threaded
numerical kernels on the same Apple M5 host. We use one cold sample per case and
no warmups. The prepared W8A8 baseline uses eight-bit weights and activations.
We take the baseline from the same benchmark invocation as the coupled boundary.
This pair, GKM, and SIGMA use the SDK build with digest prefix `41730964f2a7`.
The other eight use `c1597df820df`. Both builds use the same native binary.

Eight adaptations use prepared execution for their other linear layers. SIGMA
and Gupta–Katz–Miers (GKM) use two online workers. GKM uses signed 16-bit weights
with 11 fractional bits and arithmetic modulo $2^{64}$.
The ten sources are GKM [@gupta2026outsourcing],
[Maverick](https://arxiv.org/abs/2609.10264v1), SIGMA [@gupta2024sigma],
FuseFSS [@ma2026fusefss], BumbleBee [@lu2025bumblebee],
[PUMA](https://arxiv.org/abs/2307.12533v3), NEXUS [@zhang2025nexus],
THOR [@moon2024thor], [CacheMir](https://arxiv.org/abs/2602.11470v1), and
[ROSETTA](https://arxiv.org/abs/2609.16915v1). The comparison measures
PLLM adaptations on common weights. It does not validate the original systems.

## 3.2 PLLM novel approach A: coupled vocabulary boundary

Before the ten adaptations, we built a design that delegates both token lookup
and the full output head while keeping the prepared decoder body. In the baseline,
the client stores the public vocabulary matrix for both operations. The coupled
design adds two online workers. Each stores one copy of the tied matrix and
uses it for both operations. The client sends one distributed point function
key to each worker and combines the two replies to recover the selected
embedding. For the head, each worker projects a fresh share of the hidden state.
The client reconstructs all vocabulary scores and selects the next token.
Attention, nonlinear work, and cache state remain at the client.

The contribution is the placement of both operations around the same prepared
body. The lookup and linear sharing primitives have
prior art [@boyle2015fss; @boyle2016fss]. Neither boundary worker may combine its
view with the other. The prepared body still requires separation of Preparation
and Inference. The same-host run measures this implementation. It does not
establish security against joint observations across roles.

## 3.3 Measurements

| SDK case | Tier | Peak RSS (MiB) | CPU (s) | Disk | Network (MB) |
| :--- | :--- | ---: | ---: | :---: | ---: |
| *Prepared baseline* | *Medium* | *462 / —* | *6.28 / 9.28* | *— / —* | _154.05 / **59.81**_ |
| [SIGMA]{data-paper-rule=above} | Low | 207 / — | 34.68 / 25.39 | — / — | **840.94** / 0.00 |
| FuseFSS | Medium | 465 / — | 6.46 / 9.43 | — / — | 154.05 / **59.81** |
| PUMA | Medium | 465 / — | 6.61 / 9.58 | — / — | 154.05 / **59.81** |
| Maverick | Medium | 524 / — | 6.65 / 9.34* | — / — | 155.06 / 59.59* |
| ROSETTA | Medium | 777 / — | 8.15 / 9.00 | — / — | 154.05 / **59.81** |
| CacheMir | Medium | 880 / — | 7.14 / 9.57* | — / — | 154.05 / **59.81**\* |
| NEXUS | Medium | 1,552 / — | 10.17 / 9.65* | — / — | 154.05 / **59.81**\* |
| THOR | Medium | 1,555 / — | 10.18 / 9.59* | — / — | 154.05 / **59.81**\* |
| BumbleBee | Medium | 499 / — | 21.49 / 9.62 | — / — | 154.05 / **59.81** |
| GKM | Medium | **1,880** / — | **51.01** / **36.41** | — / — | 87.23 / 0.00 |
| [PLLM novel approach A]{data-paper-rule=above} | Low | 210 / — | 8.26 / 12.79 | — / — | 19.77 / **59.81** |

**Table 1.** Resource costs of one cold SDK request per case. Pairs show client /
aggregate remote for RSS, CPU, and disk, and client-facing / between-remotes
for network. Bold marks the highest reported value for each metric, including
ties. Client RSS is the SDK process high-water mark and assigns the tier.
CPU runs from benchmark startup for the client and process start for named
remote roles, through the first complete response. Network counts serialized
bodies, including setup and recorded teardown. Between-remotes bytes are the
covered total minus client-facing bytes.
An asterisk marks cases where the evaluator is omitted from remote CPU and
network accounting. A dash means unmeasured: the reports have separate process
peaks but no complete simultaneous remote peak, and neither side has disk
counters. A zero means no traffic recorded in that part of the ledger. MB is
decimal; MiB is binary.

| SDK case | First text (s) | Request (s) | Accepted tok/s | Covered online / total (MB) |
| :--- | ---: | ---: | ---: | ---: |
| *Prepared baseline* | *4.98* | *9.96* | ***0.201*** | *8.05 / 213.86* |
| [SIGMA]{data-paper-rule=above} | 27.35 | 38.08 | 0.053 | **716.10** / **840.94** |
| FuseFSS | 5.20 | 10.43 | 0.192 | 8.05 / 213.86 |
| PUMA | 5.29 | 10.62 | 0.188 | 8.05 / 213.86 |
| Maverick | 5.38 | 10.70 | 0.187 | 8.01 / 214.65 |
| ROSETTA | 5.99 | 12.00 | 0.167 | 8.05 / 213.86 |
| CacheMir | 6.82 | 12.90 | 0.155 | 8.05 / 213.86 |
| NEXUS | 9.95 | 18.25 | 0.110 | 8.05 / 213.86 |
| THOR | 11.57 | 20.25 | 0.099 | 8.05 / 213.86 |
| BumbleBee | 17.27 | 25.50 | 0.078 | 8.05 / 213.86 |
| GKM | **76.06** | **76.79** | 0.026 | 44.52 / 87.23 |
| [PLLM novel approach A]{data-paper-rule=above} | 6.96 | 11.97 | 0.167 | 10.51 / 79.58 |

**Table 2.** Response performance and covered traffic for the same requests.
Bold marks the highest reported value for each metric, including ties.
Accepted tokens per second use full-request time. Total traffic includes setup.

Two cases fit Low in this workload. All twelve fit Medium and High because the
ceilings are nested. The workload does not test any case above 2 GiB. A sample
below a ceiling gives evidence for that run only.

Maverick uses coded delegation for the first layer's query, key, and value
projections. Its evaluator process receives public weights and masked values. The SDK
checks each claim before use. NEXUS and THOR replace softmax, which normalizes
attention scores, for one head in layer zero. NEXUS uses repeated squaring; THOR
squares and normalizes. CacheMir keeps an encrypted KV cache slice with two
features across two query heads from prefill to decode. All three use a separate
evaluator process and CKKS for approximate arithmetic on ciphertext. The SDK
holds the decryption keys.

BumbleBee selects the public vocabulary block and evaluates the lookup and
repacking inside the client. It uses BFV, a scheme for exact modular arithmetic
on ciphertext.
ROSETTA uses BFV for a reciprocal lookup in one attention head in layer zero.
It omits the source paper's full conversion between encryption schemes. The
PUMA row tests its clipped softmax on the client. It does not test replicated
arithmetic.

FuseFSS uses shares for a floor rescale on 32 gated channels in the first layer.
Both evaluators stay inside the client. SIGMA sends masked values and party keys to two
workers for gated SiLU, an activation calculation. The client keeps the
rest of the decoder state in clear form. GKM keeps clear nonlinear computation
and KV state at the client and checks the full response before release.

All twelve cases return ` jumps over` and record zero plaintext prompt bytes or
token IDs sent to workers. These audits cover the recorded runtime paths.
The prepared traffic ledger omits the separate CKKS and Maverick evaluator
sockets. The named-provider CPU and memory counters omit these processes too.
The available counters cannot give comparable all-role CPU or whole-host memory.
The two-worker ledger excludes model descriptors and monitoring. Both ledgers
exclude cold checkpoint distribution and transport overhead. The
[benchmark guide](https://github.com/blairhudson/pllm/blob/main/examples/papers/runnable/README.md#reproduce-the-sdk-comparison)
gives the commands and report fields. See
[the claim-to-evidence matrix](https://github.com/blairhudson/pllm/blob/main/paper/CLAIMS-AND-EVIDENCE.md)
for implementation evidence and historical results.

# 4 Interpretation and research directions

## 4.1 What the measurements show

**Boundary offload moves the prepared body into Low.** Against its
paired baseline, it reduces SDK peak RSS by 54% and setup-inclusive client-facing
traffic from 154.05 to 19.77 MB. The client bundle falls from 145.98 MB to 9.24 MB,
while covered traffic between providers stays at 59.81 MB. Online traffic
rises from 8.05 to 10.51 MB. Full-head replies account for 2.43 MB across
the two output tokens. The request takes 2.02 s longer. Client CPU rises from
6.28 to 8.26 s and aggregate remote CPU from 9.28 to 12.79 s. Almost all the
extra wall time occurs before first
text in this pair. The placement reduces cold client memory and bundle delivery
here. Longer sessions need a separate measure of the recurring work at both
additional workers. The traffic saving excludes checkpoint distribution.
The client still sends requests and reconstructs replies. Two additional workers
each hold the vocabulary matrix; the run does not quantify the resulting change
in combined remote memory or disk use.

**Setup changes which cost matters.** The prepared baseline records 8.05 MB
online and 213.86 MB with setup, about 27 times as much. GKM records more
online traffic but less setup-inclusive traffic in its own ledger. A method
that saves online bytes can still cost more for a client that makes one request.
For repeat use, the answer depends on which material the protocol can reuse.
Differences in link coverage prevent a total-traffic ranking.

**Low device memory can shift cost to the network.** SIGMA records the lowest SDK
process peak at 207 MiB. It also records 716.10 MB online. Party keys account
for 595.26 MB of that traffic. This makes key delivery a concrete target for
research on clients with limited memory and bandwidth. SIGMA and the coupled
boundary differ by about 3.5 MiB in client RSS and by more than 26 s in full-request
time. Their protection and provider roles differ. The Low ceiling identifies
which placements fit. The client-facing bytes show why they may suit different
devices: a device may have enough RAM for SIGMA but lack the bandwidth to run
it at an acceptable latency.

**Verification changes when output has value.** GKM delivers its first accepted
text at 76.06 s in a 76.79 s request. It releases no tentative tokens.
The application cannot use an early token, even if the decoder computes it.
That matters for an interactive client more than for a task that uses the
complete answer. These measurements do not isolate the cost of verification.

**Placement changes what a small overhead buys.** FuseFSS and PUMA finish
within 0.11 s of the original prepared run (10.53 s) on the same SDK build.
Their evaluated changes run inside the trusted client. These times do not
predict the cost when independent providers run those operations. The CKKS
cases take 12.90 to 20.25 s with similar recorded traffic, and their ledgers omit
evaluator links. Client CPU helps identify work that remains local, but it cannot
separate evaluation, key handling, and serialization across roles.

## 4.2 What the field should measure next

**Improve system performance within each client tier.** Compare placements of
weights, activations, and cache state under one client memory ceiling.
Measure how much model work moves to providers and how much protocol work it
adds. Hold the workload, quality, privacy assumptions, provider capacity, and
network conditions fixed. Compare first accepted text and throughput alongside
client and aggregate remote memory, CPU, disk, and network. In Medium and High, test
whether keeping selected data on the client removes enough exchanges to improve
the full request. Use larger models and longer contexts to test where Low and
Medium stop fitting. For replicated vocabulary and cache placement, collect
simultaneous remote RSS and disk footprint and I/O with warm and cold caches.
Without those costs, a smaller client cannot tell us whether the deployment
became cheaper or just moved the bill.

**Measure when setup pays off.** Vary the number of requests per session, input
length, output length, and link delay. Separate reusable public material from
fresh private material. Measure bytes and rounds on every evaluator link, and
account for CPU and memory over the same windows. For vocabulary placement,
measure when the recurring lookup and head traffic outweigh the smaller client
bundle. Vary vocabulary size and hold total provider capacity fixed. Test
whether compact head replies preserve private selection and exact token feedback.

**Target the dominant cost without changing protection.** For SIGMA, compare
fewer or more compact key transfers under the same one-use rules. For encrypted
and shared computation, compare returning intermediate values to the client
with keeping them protected across attention, cache updates, and nonlinear work.
Measure conversions and rounds with actual token feedback. Compare only
deployments with equivalent role, corruption, and disclosure assumptions.

**Design for time to trusted output.** Compare per-token or bounded-batch
verification with request-end verification under the same soundness target.
Report first accepted text, full-request time, and streaming decode separately.
Use longer outputs and report withheld or rejected results. Faster display of
unverified tokens does not improve time to trusted output.

**Test correctness and quality before ranking.** Compare protected results
with the same clear arithmetic, then compare that arithmetic with an independent
model reference. Use repeated runs, held-out prompts, and longer contexts.
Report uncertainty and failed admission alongside accepted responses. A common
two-token result cannot establish task quality or source-paper fidelity.

# 5 Conclusion

PLLM compares ten adaptations, a prepared baseline, and a coupled vocabulary
boundary on one SDK workload. Vocabulary offload brings the prepared execution
into Low while adding request time and online traffic. That trade-off illustrates
the research objective: fit smaller clients, then improve end-to-end performance
within each tier under matched protection and provider budgets.

# References
