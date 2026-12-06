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
  Private language model inference lets a client use remote computation while it keeps prompts and responses private under a stated security model. PLLM uses nested client memory ceilings to study how far computation and storage can move off the client. Within each tier, it measures the performance of the client, providers, and network. We compare a prepared baseline, ten adaptations of published techniques, and PLLM's own vocabulary-boundary design. All twelve cases complete full SDK requests with the same open-weight Qwen checkpoint. The vocabulary-boundary design reduces SDK peak memory from 462 to 210 MiB, within the 256 MiB Low tier, and increases online traffic. SIGMA also fits Low but sends 716 MB online on covered links. GKM releases text only after request-end verification. The results identify costs to reduce within each tier while preserving protection.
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

We contribute a common execution and measurement interface [@pllm2026], a
coupled vocabulary-boundary design, and a full-request comparison of that
design with a prepared baseline and ten adaptations.
The comparison fixes the checkpoint and request. It records differences in
arithmetic, privacy boundaries, and acceptance rules.

Our research has two steps. First, move model work and storage off the client
to reach a smaller client memory tier. Then improve the performance of the
client and its remote providers within that tier. Appendix C.3 defines the
memory ceilings.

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
processes on one host do not demonstrate independent operation. Appendix E
describes the baseline contracts.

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
Listing 1 in Appendix D gives the SDK configuration.

Python controls the experiment and role lifecycles. Rust supplies schedules,
kernels, and bounded message formats. Model adapters describe prefill and decode
with a shared representation. A schedule records who computes each value and
where state goes next. The runtime retires one-use material to prevent reuse.
Retirement does not prove secure erasure.

For example, `MlpPrefillTiling` splits some prefill operations into smaller
groups without changing the calculation. The compiler checks which operations
use the intermediate values. An installed-wheel test suite passes 29 tests,
with 29,592 byte-equal logits and active KV values on generated fixtures.
Appendix D separates this exact-state test from other reference checks.

# 2 What to measure in private inference

A request trades client work for protected computation, extra data, and setup.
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

**CPU time** measures work that wall time can hide when processes operate in
parallel. Client CPU shows the work that remains at the trusted endpoint.
Provider CPU shows work such as share evaluation or preparation. An aggregate
requires compatible windows and coverage of all relevant roles.

**Peak resident set size (RSS)** measures the greatest observed memory in the
stated process scope. Moving work off the client can reduce device memory while
increasing provider memory. A deployment budget requires simultaneous
measurements across the relevant processes. The sum of separate process peaks
cannot give that result. Appendix C defines the full-client tiers.

The tiers are nested: Low allows 256 MiB, Medium allows 2 GiB, and High
allows 16 GiB. A smaller client peak can make an execution available to more
clients. Within a tier, latency, traffic, and total compute show whether the
client and the providers benefit from the choice of what to offload. Client CPU
shows how much work remains on the device.

**Communication** measures data that can limit slow links and add provider cost.
Count each directed transfer once. Separate online bodies from setup-inclusive
traffic because keys, public bundles, and private corrections can change the result.
Also separate client traffic from traffic between providers. Message rounds
matter on high-delay links, even when total bytes stay constant. Message bodies
exclude transport headers and retransmissions.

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
for cached decode. No isolated operator measurements enter Table 1.

Each case uses a fresh process, an existing checkpoint cache, and single-threaded
numerical kernels on the same Apple M5 host. We use one cold sample per case and
no warmups. The prepared W8A8 baseline uses eight-bit weights and activations.
We take the baseline from the same benchmark invocation as the coupled boundary.
This pair, GKM, and SIGMA use the SDK build with digest prefix `41730964f2a7`.
The other eight use `c1597df820df`. Both builds use the same native binary.

Eight adaptations use prepared execution for their other linear layers. SIGMA
and Gupta–Katz–Miers (GKM) use two online workers. GKM uses signed 16-bit weights
with 11 fractional bits and arithmetic modulo $2^{64}$. Appendix F links each
adaptation to its source and distinguishes the common workload from original-model validation.

## 3.2 PLLM's coupled vocabulary boundary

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
body [@pllm2026boundaryevidence]. The lookup and linear sharing primitives have
prior art [@boyle2015fss; @boyle2016fss]. Neither boundary worker may combine its
view with the other. The prepared body still requires separation of Preparation
and Inference. The same-host run measures this implementation. It does not
establish security against joint observations across roles.

## 3.3 Measurements

| SDK case | Tier | RSS (MiB) | CPU (s) | First text (s) | Request (s) | Accepted tok/s | Online / total (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| PLLM coupled boundary | Low | 210 | 8.26 | 6.96 | 11.97 | 0.167 | 10.51 / 79.58 |
| SIGMA | Low | 207 | 34.68 | 27.35 | 38.08 | 0.053 | 716.10 / 840.94 |
| Prepared baseline | Medium | 462 | 6.28 | 4.98 | 9.96 | 0.201 | 8.05 / 213.86 |
| FuseFSS | Medium | 465 | 6.46 | 5.20 | 10.43 | 0.192 | 8.05 / 213.86 |
| PUMA | Medium | 465 | 6.61 | 5.29 | 10.62 | 0.188 | 8.05 / 213.86 |
| Maverick | Medium | 524 | 6.65 | 5.38 | 10.70 | 0.187 | 8.01 / 214.65 |
| ROSETTA | Medium | 777 | 8.15 | 5.99 | 12.00 | 0.167 | 8.05 / 213.86 |
| CacheMir | Medium | 880 | 7.14 | 6.82 | 12.90 | 0.155 | 8.05 / 213.86 |
| NEXUS | Medium | 1,552 | 10.17 | 9.95 | 18.25 | 0.110 | 8.05 / 213.86 |
| THOR | Medium | 1,555 | 10.18 | 11.57 | 20.25 | 0.099 | 8.05 / 213.86 |
| BumbleBee | Medium | 499 | 21.49 | 17.27 | 25.50 | 0.078 | 8.05 / 213.86 |
| GKM | Medium | 1,880 | 51.01 | 76.06 | 76.79 | 0.026 | 44.52 / 87.23 |

**Table 1.** One cold SDK request per case. Client CPU covers benchmark start
through the first full response. Client RSS is the SDK process high-water mark.
Tier is the smallest ceiling that fits the measured complete-client peak.
Accepted tokens per second use full-request time. Total traffic includes setup
on the covered links. MB is decimal. MiB is binary.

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
Appendix G gives the exact report fields and accounting limits.

# 4 Interpretation and research directions

## 4.1 What the measurements show

**Boundary offload moves the prepared body into Low.** Against its
paired baseline, it reduces SDK peak RSS by 54% and setup-inclusive covered
traffic by 63%. The client bundle falls from 145.98 MB to 9.24 MB, while
delivery of prepared body corrections stays at 59.80 MB. Online traffic
rises from 8.05 to 10.51 MB. Full-head replies account for 2.43 MB across
the two output tokens. The request takes 2.02 s longer and uses 1.98 more
seconds of client CPU. Almost all the extra wall time occurs before first
text in this pair. The placement reduces cold client memory and bundle delivery
here. Longer sessions need a separate measure of the recurring work at both
additional workers. The traffic saving excludes checkpoint distribution.
The client CPU increase shows why offloaded model work does not always reduce
the work left at the client. It still sends requests and reconstructs replies.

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
which placements fit, while the other metrics show what each placement costs.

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
network conditions fixed. Compare first accepted text, throughput, complete
traffic, and CPU and memory costs across all roles. In Medium and High, test
whether keeping selected data on the client removes enough exchanges to improve
the full request. Use larger models and longer contexts to test where Low and
Medium stop fitting.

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
within each tier under matched protection and provider budgets. Appendix H gives
the reproduction procedure.

```{=latex}
\clearpage
\appendix
```

# Appendix A: retained historical case studies

These records keep the values from the earlier manuscript and their initial
limits. They are not the new matched publication evaluation.

## A.1 Dispatch under emulated links

The dispatch study (W1) compares four Qwen2.5-0.5B-Instruct candidates with
eight-bit weights and activations (W8A8). The workload has 39 input tokens and
eight generated tokens. Local link emulation gives each party a shared 100 Mbps
downlink and 40 Mbps uplink. An added 20 ms egress delay at each endpoint
gives 40 ms more request–reply delay. All four candidates give the same output
digests.

The seed-first schedule sends the independent worker request first. Offset
decode throughput then increases from 0.1027 to 0.1994 tokens/s
($1.94\times$), with the same online application-body bytes (Table 2).
Prepared delivery and issuance at the same time increase request throughput by
17.3%, with a small change in decode throughput. Thus, scheduling decreases
observed latency, but does not decrease bytes. Each configuration has one
sample. The study does not measure latency distributions.

| Candidate | Request (s) | Decode (tok/s) | Body MB |
| :--- | ---: | ---: | ---: |
| Prepared control | 122.87 | 0.1976 | 71.193 |
| Prepared overlap | 104.73 | 0.1984 | 71.193 |
| Offset control | 155.01 | 0.1027 | 112.005 |
| Offset seed-first | 105.33 | 0.1994 | 112.005 |

**Table 2.** Local link-emulation results (W1). The study has one sample for each
candidate. Request timing does not include provider startup or checkpoint
distribution. Body MB gives decimal megabytes of online application bodies.

## A.2 Preprocessing and memory

A different Qwen2.5 W8A8 study (C1) measures CPU from benchmark and role startup
through generation of one token from 30 input tokens. Each placement has one
cold-first response. The cost window does not include source resolution before
benchmark startup.

Aggregate CPU is 11.71 s for clear client execution and 28.65 s for two workers.
It is 34.66 s for prepared execution and 142.83 s for verified prepared
execution. Preparation alone uses 109.87 CPU seconds in the verified variant.
Prepared execution uses more aggregate CPU than the two-worker control in this
workload, although it moves a product offline. Clear execution is a computation
reference with no remote outsourcing.

The paging study (M1) isolates Qwen3-4B Preparation on an arm64 macOS host with
32 GiB RAM. It uses 144 stages, 71 rows for each stage, a four-stage window, and two
new processes for each mode. Paging decreases median peak RSS from 4,613.77 to
739.09 MB ($6.24\times$). The corrections have the same contents when the
comparison does not include timing. CPU for loading and issuance increases
12.41%. Each paged process adds 3.63 GB of private snapshots.

This decrease applies to Preparation-process RSS in the isolated probe. It does
not apply to client memory or full-response memory. The RSS measure does not
include filesystem cache.

## A.3 Numerical fidelity

Numerical evaluation has two necessary comparisons. One compares protected
execution with the same unprotected integer computation. The other compares the
integer computation with an independent model reference. Agreement between PLLM variants
is evidence of internal consistency. The same numerical error can occur in all
variants.

Archived tests Q1 and Q2 compare local clear-kernel prefill with an independent
FP32 implementation on two prompts for each model. For each of Qwen2.5-0.5B and
Qwen3-0.6B, top-token agreement is 1/2 with W8A8. It is 0/2 with four-bit weights
and activations (W4A4). These historical tests are different from the performance
studies and do not measure generation quality.

# Appendix B: historical artifact index

Repository snapshot `54605c1bcc699d801bc3b62d9b02c17d69a56f0e` contains these
records [@pllm2026]. This snapshot identifies the reviewed archive, not the
execution revision of each historical experiment. Placeholder A1/P1-E identifies
the missing execution metadata.

| ID | Archived record | Evidence scope |
| :--- | :--- | :--- |
| W1 | [WAN dispatch comparison (4 October 2026)](https://github.com/blairhudson/pllm/blob/54605c1bcc699d801bc3b62d9b02c17d69a56f0e/docs/evidence/wan-tps-qwen25-2026-10-04.json) | Four candidates each have one sample with local link emulation. All output digests are the same. |
| C1 | [Cold-first CPU comparison (26 September 2026)](https://github.com/blairhudson/pllm/blob/54605c1bcc699d801bc3b62d9b02c17d69a56f0e/docs/evidence/slalom-prepared-topologies-cold-cpu-2026-09-26.json) | Each placement has one response. The window includes benchmark and role startup, but not earlier source resolution. |
| M1 | [Qwen3-4B Preparation paging (5 October 2026)](https://github.com/blairhudson/pllm/blob/54605c1bcc699d801bc3b62d9b02c17d69a56f0e/docs/evidence/preparation-memory-qwen3-4b-2026-10-05.json) | Each mode uses two new processes. This is an isolated probe, not a full response. |
| Q1 | [Qwen2.5-0.5B reference check (24 September 2026)](https://github.com/blairhudson/pllm/blob/54605c1bcc699d801bc3b62d9b02c17d69a56f0e/docs/evidence/qwen2.5-0.5b-reference-quality-2026-09-24.json) | Two prompts compare local clear-kernel prefill with an FP32 reference. |
| Q2 | [Qwen3-0.6B reference check (24 September 2026)](https://github.com/blairhudson/pllm/blob/54605c1bcc699d801bc3b62d9b02c17d69a56f0e/docs/evidence/qwen3-0.6b-reference-quality-2026-09-24.json) | The model/source identity is different. Its prefill tests have the same two-prompt scope as Q1. |

# Appendix C: comparison-contract details

## C.1 Background terminology

Language-model applications process private documents, conversation histories, and
application state. Remote inference gives clients more computation capacity, but
usual services receive the information that they process. Encryption in transit
keeps data private on the connection, but the service receives the information.
Local inference keeps the information at the client, which must do the computation
and keep the model. Can a client with small resource budgets use
remote computation while its private inputs and intermediate state stay private
from each service operator?

Private multi-party inference divides computation between a client and providers
under specified security assumptions. Additive shares reconstruct a secret value,
but each fresh uniform share is independent of that value. Providers can calculate
public linear operations on shares. Nonlinear operations need additional
protocols or trusted-client computation. CrypTen and Cheetah supply relevant
secure-computation methods
[@knott2021crypten; @huang2022cheetah].

More servers alone do not give privacy. Collusion combines information that the
protocol keeps separate. The collusion model identifies which groups preserve
the guarantee. A semi-honest party obeys the protocol but examines its received
information. A malicious party can depart from the protocol. Privacy and correct
computation remain different properties.

Input and output privacy does not, by itself, give model privacy. Homomorphic
encryption, garbled circuits, and function secret sharing are other methods for
private computation. Trusted execution uses hardware assumptions. These methods
have different security and deployment requirements [@chen2022thex;
@zahur2015halfgates; @gupta2024sigma; @tramer2019slalom].

Autoregressive language models give output tokens in sequence. Prefill processes
the input prompt, and decode calculates each subsequent output from earlier tokens.
Attention keeps keys and values from processed tokens in the key-value (KV) cache. Logits give
the scores from which the client selects the next token. Nonlinear functions,
normalization, and numerical conversions add work beyond a public matrix product.

Provider-owned body weights do not remove client costs for vocabulary lookup,
output prediction, tokenization, persistent state, and temporary buffers.

Preprocessing can decrease online latency without less total work. Less client
traffic can mean more provider traffic. Less resident storage can mean more
temporary memory and file I/O. Quantization approximates values with a smaller
numerical set and can change model behavior. Thus, a fast protected operator can
be part of a slow full request.

Current frameworks use different models, numerical formats, adversary
assumptions, and environments. Recent reviews examine reproducibility,
standardized benchmarks, and comparison contracts [@chen2026sok;
@das2026comparability; @albadawi2026sok; @kei2026sok]. Because of these differences,
comparisons with a constant client budget are not easy. Software implementations, specified
assumptions, and measurements through the request lifecycle are necessary for a
comparison.

The baseline paths for full requests keep nonlinear computation and decoder
state at the client. Other research operators have their own execution scope. An
operator in the framework is not, by itself, evidence of a full private decoder
or a new security proof.

## C.2 Functionality, numerics, and security

The common workload is decoder inference with public model weights. Some selected
source methods additionally protect the model. Their source contracts keep that
property distinct from the common workload. Each role contract specifies input,
intermediate-value, and output privacy. A numerical contract specifies formats,
arithmetic rules, and permitted errors.

Version 1 of the comparison contract sets the conditions before measurements
start. These conditions include the checkpoint identity, numerical representation,
workload, sampling, permitted leakage, adversary assumptions, lifecycle, and
resources. Verified and unverified results keep different contracts. The artifact
contains the machine-readable constants and full rules in
`paper/comparison-contract.v1.json` and `paper/COMPARISON-CONTRACT.md`.

The baseline remote profile includes static semi-honest corruption of at most one
provider role. With static corruption, the adversary selects the compromised role
before computation starts. The assumptions include a trusted client and setup, with
confidential authenticated channels. A more permissive collusion model makes a new
composition argument necessary. The number of roles alone does not give this
argument.

The profile gives providers public geometry, processed lengths, message sizes,
access patterns at each stage, timing, and termination. Secret token indices do
not become public access patterns through a change of label. Client-only
execution is a computation reference. Verified-linear methods, protected-model
methods, and methods with trusted hardware keep their other assumptions. A comparison with an
unavailable competitor stays unresolved.

The exact-execution track compares the protected decoder with the same unprotected
quantized decoder. It compares all logits, active KV values, positions, processed
history, pending selections, and sampler behavior. These comparisons are
different from numerical fidelity to an independent BF16/FP32 reference and from
task quality.
Before tests of changed numerical methods, a quality-matched track must have a
specified task suite and permitted quality loss. Agreement on some selected
tokens does not give the identity of an exact-execution result.

## C.3 Client-memory tiers

| Tier | Whole-client ceiling |
| :--- | ---: |
| Low | 256 MiB |
| Medium | 2 GiB |
| High | 16 GiB |

These nested ceilings are PLLM evaluation conventions, not industry standards or
total device-RAM requirements. Each ceiling is eight times the previous ceiling,
which gives a coarse logarithmic budget grid. The Low tier has a memory limit much less than
a GiB. These limits do not come from a device survey and give no evidence of
suitability for an application.

Each report must give measured peaks. It must give sensitivity at 0.75, 0.875, 1,
1.125 and 1.25 times each ceiling. The Low grid is thus 192/224/256/288/320 MiB.
Appendix G.3 gives historical observations. Measurements near the
Medium and High limits are unavailable.

Observed eligibility uses the largest peak for the full client across accepted
replicates, each with a new process. The usual response worker includes the SDK,
supervisor, dashboard, relay, and audit. The client-memory measure also includes
each other client helper. For a client with multiple processes, the
measurement must include their memory at the same time. The sum of peaks from
different times does not give this measurement.

Other memory measures stay outside this client-memory measure. They include
provider peaks, private files, filesystem cache, GPU allocations, and device
memory. Observed eligibility from resident set size (RSS) is different from
conservative admission decisions before runtime work. A measured peak below a
ceiling does not set an upper bound for subsequent runs.

## C.4 Costs and lifecycle

Measurements use specified cost windows. A cost window is an interval with
specified start and end events and a specified set of roles. The primary measures
are client RSS/CPU, Preparation CPU/RSS, online time to first token, N−1 decode
throughput, and all-link traffic. Each report must also include full-request
latency, time from startup through cleanup, aggregate CPU, and artifact/storage
costs. Missing measurements stay unknown. If Preparation has no role in a run,
this absence is not a measurement of zero preparation cost.

The comparison uses different cost windows for different initial conditions. In
the retained source-present cold requests, a fresh client has an empty public
bundle cache while workers already hold checkpoint and tokenizer sources. Other
conditions include warm public artifacts with new private material, repeated
or continued workloads, and source-cold deployment. Public indexes, certificates,
checkpoints, and preprocessing have costs before the response.
These costs belong in the applicable window.

All-link application bodies, TCP-stream bytes, and physical-wire traffic are
different measures. A report divides base traffic from output-dependent traffic
only if it can identify the correct part for all bytes.

An eligible configuration obeys the comparison's security, memory, and outsourcing
rules. Researchers set these rules before the comparison. An eligible configuration is on
the frontier if no eligible competitor is better in one metric and no worse in the others.

Predominantly remote execution puts at least 90% of logical
body-linear multiply-accumulate operations (MACs) outside the client in each
phase. This limit applies to prefill and decode independently. Thus, the client
does at most one-tenth of this work, not one-tenth of total CPU work.

The denominator counts each logical product one time. Protocol duplication and
preprocessing add costs beyond this count. The denominator does not include
lookup, the output head, attention products, or nonlinear work. Reports must give
80/85/90/95/100% sensitivity. A per-row counter alone does not give sufficient
evidence of remote-share eligibility in each phase. The comparison keeps individual metrics instead of one
weighted score for all methods.

More workers can add trust requirements and aggregate bandwidth. The per-party
profile gives each role 100/40 Mbps down/up. The normalized profile keeps the
client access allowance. It divides a constant 200/80 Mbps provider pool, four
CPU-core equivalents, and 8 GiB equally between providers. These budgets are
synthetic comparison conditions.

Current native execution applies the link partitions without controls for the
aggregate CPU/RSS pool. Such a run has the label link-normalized only. Evidence
with full resource normalization is necessary.

# Appendix D: implementation contracts and controls

## D.1 Experiment interface

An `Experiment` contains an immutable `Pipeline`, a `Deployment`, and an
`ExecutionBudget`. The pipeline contains the model source and typed components.
The deployment gives placement intent, and the budget bounds requests and token
counts. Canonical serialization gives configuration and pipeline digests. A
profile name does not replace the component specification. Listing 1 shows the
Python software development kit (SDK) [@pllm2026].

Resolution identifies a supported composition and its role graph. It does not
load a checkpoint or prove that a request fits available memory. Source-aware
admission and compilation then bind model files, numerical choices, workload,
stage schedule, and roles. Unsupported combinations reject instead of selecting
another method. The SDK, command-line benchmark, and gateway consume the same
experiment contract (Figure 1).

``` python
from pllm import (
    Deployment, ExecutionBudget, Experiment, Model,
)
from pllm.kernels import Cpu
from pllm.profiles import MaskedLinearCpu

model = Model.hf(
    "Qwen/Qwen2.5-0.5B-Instruct",
    revision="7ae557604adf67be50417f59c2c2f167def9a775",
)
experiment = Experiment(
    "prepared-qwen",
    MaskedLinearCpu(model, kernels=Cpu(threads=4)),
    Deployment.local(root="local://paper"),
    ExecutionBudget(
        requests=4, max_input_tokens=64, max_new_tokens=8,
    ),
)
resolved = experiment.resolve()
assert resolved.requires_preparation
```

**Listing 1. Experiment configuration.** The configuration uses a pinned model, a
CPU kernel, a local deployment, and a request budget. Resolution does
configuration tests without inference. The example puts roles on one host for
development.

## D.2 Model representation and components

Model adapters put decoder operators, layer identities, and persistent state into
the same intermediate representation (IR). Compiler passes use these fields
instead of the different node names in each model. Available adapters include
Qwen2 and dense Qwen3. An adapter supplies the model representation. Tests of
checkpoint execution and numerical fidelity give different evidence.

Python controls experiments, source resolution, and role lifecycles. Rust supplies
integer kernels, scheduling, bounded codecs, and one-use material through a PyO3
interface. Thus, researchers make experiments in Python, and native code
does tests of numerical and resource limits. Components select quantization,
linear protocols, kernels, caching, verification, and placement. The compiler
identifies compatible combinations.

The runtime schedule separates prefill and decode. Each step identifies its
operations, input values, weights, outputs, and executor. The schedule binds the
model plan and component composition. State inputs and outputs describe the
handoff between phases. This representation lets protocols share model structure
without a common arithmetic representation or privacy proof.

Method-specific admission applies bounds before the corresponding resource
allocation. Relevant bounds include source geometry, graph size, tensor storage,
frames, and consumable material. Runtime owners keep private seeds and pending
operations outside public configurations. Failure and cancellation retire these
owners under the selected lifecycle contract. A resource estimate remains
different from measured RSS or an enforced operating-system limit.

Client-side weight paging uses authenticated private snapshots for local token
lookup and output-head execution. It keeps the same decoder semantics. A
researcher can also select Preparation paging independently. The historical
Preparation measurements in Appendix A occurred before this installed option.
They apply only to the isolated probe.

## D.3 An extension and its tests

`MlpPrefillTiling` extends the framework through its current interfaces. It finds
row-independent regions with gate/up, SiLU, multiply, and down-projection
operations. The compiler rejects a region if outside operations use its intermediate
values. The scheduler does computation on public row tiles of bounded size.

Full outputs, attention, and KV keep the same semantics. The native
contract binds the source plan, schedule, composition, and tile size. Before
execution, the runtime rejects Metal and verified compositions that are not
compatible with this extension.

A historical replay from an installed wheel with a specified identity does 29 tests of the
extension, source binding, and full nonlinear operators. Generated Qwen2, Qwen3,
and Llama fixtures give the same bytes for 29,592 logit and active-KV values with
and without tiling. These tests include batched prefill and three decode steps
with the same tokens.

Comparisons with independent Transformers FP32 execution give maximum logit
errors of 0.042739 for Qwen2, 0.051512 for Qwen3, and 0.047203 for Llama. All three
errors are below the specified fixture tolerance of 0.1. This comparison measures
quantization fidelity. It gives no evidence of exact FP32 results or task quality
on representative workloads.

A different replay uses a build from an empty target directory and a new
environment. It compares 180 array pairs with 88,776 logit and active-KV values
across full and tiled runs of the same fixture families. This replay uses a different native
binary and keeps its own identity. The earlier execution records keep their
initial labels.

The installed-wheel replay also completes the ordinary response benchmark and
prepared SDK example through local provider child processes and an HTTP gateway.

A separate historical replay uses a cached checkpoint and its own build for inference with
the pinned Qwen configuration in Listing 1 without changes. The SDK and gateway each process
40 input and eight output tokens. They give the same text and record zero swap
growth. The SDK audit records masked stages and zero plaintext prompt/token-ID
bytes sent.

These function tests use an in-process ASGI gateway and TCP provider processes.
Their records bind provider imports and before/after checkpoint-file locks.
They do not establish performance or independent operators.

`paper/IMPLEMENTATION-EVIDENCE.md` identifies the historical tests and ordinary
test entry points. An independent oracle supplies the expected results.
Appendix H specifies the remaining reproduction requirements.

# Appendix E: baseline protocols and custody

The trusted client keeps plaintext inputs, activation scales, nonlinear
operations, decoder state, and output selection. The client does token lookup and
usually the output-head computation locally. An application gateway operates inside this trust
boundary. Providers hold public transformer-body weights.

The distributed protocols use honest-but-curious services, which obey the
protocol and the specified collusion restriction. Honest-but-curious has the same
meaning as semi-honest. The client can also do the Preparation work. Processes on one
host use the implementation but give no evidence of separation between operators.

The algebraic privacy model does not include time. It gives providers the public
weights, geometry, admitted lengths, and semantic stopping information.
Semantic stopping obeys the decoder's token rules and request limits.
The model assumes that those choices are independent of cryptographic randomness.
Implementation timing and side channels make further analysis necessary.
Transport authentication does tests of role identities, but it gives no evidence
of non-collusion.

A one-use owner is a program object that controls access to consumable protocol
material. Logical retirement of this owner is different from secure erasure. The
runtime can prevent use of an owner again. But a party with copies of the seeds
can calculate the masks again.
Thus, the present runtime gives no guarantee for adaptive compromise or forensic
erasure.

## E.1 Two-worker execution {#two-worker-execution}

The public integer matrix is $W\in R^{m\times n}$, and the encoded activation is
$x\in R^n$. The numerical configuration supplies a finite ring $R$. The client
makes new additive shares $a$ and $b=x-a$. Each of two workers receives one
share and sends its product with $W$. The client adds the products:

$$
Wa+Wb=Wx.
$$

With uniform masks, either share is independent of $x$ in this algebraic model.
Seed-based encodings also have expansion assumptions. The workers
calculate two matrix products in total. This is two times the body-linear
arithmetic of a clear product. This arithmetic count does not give total CPU time
for a request.

## E.2 Prepared execution {#prepared-execution}

Prepared execution does mask preparation before online computation. New client
seed material gives an input mask $r$, an output mask $s$, and a one-use ticket
for each stage row. Preparation calculates $c=Wr-s$ and sends this correction
to Inference before online work starts. The client then sends the ticket and
$u=x-r$. Inference sends:

$$
Wu+c=W(x-r)+Wr-s=Wx-s.
$$

The client adds $s$ to reconstruct the bounded integer result. It does scaling and
nonlinear computation locally. Preparation stays idle during online execution. Reserved
material becomes unusable after use, cancellation, replay, or failure, so
new material is necessary for subsequent requests. Prefill uses batches of rows,
and decode uses the same authenticated connection again.

This method removes one product from the online critical path. The total across
preparation and online computation stays at two products. Optional Freivalds
tests at the client use new projections from Preparation, with Slalom's verified
delegation as the reference [@tramer2019slalom]. PLLM's placement does not use
trusted execution hardware. These tests do not give protection against malicious
Preparation.

# Appendix F: governing sources and method contracts

CrypTen supplies secure tensor computation and a machine-learning interface
[@knott2021crypten]. Cheetah gives two-party neural-network protocols
[@huang2022cheetah]. THE-X examines homomorphic Transformer evaluation
[@chen2022thex]. Slalom uses trusted hardware with private verified delegation
[@tramer2019slalom]. These papers give different references for the design.
A citation alone is not evidence of a PLLM reproduction.

The source review identifies ten methods for independent implementation.
The following table cites the governing versions. Git records changes to the
citations and method contracts.

| Selected method | Governing source | Comparison focus |
| :--- | :--- | :--- |
| Gupta–Katz–Miers | ePrint 2026/1849, reviewed revision [@gupta2026outsourcing] | Private lookup and verified public linear delegation |
| Maverick | [arXiv:2609.10264v1](https://arxiv.org/abs/2609.10264v1) | Coded private and verifiable delegation |
| SIGMA | PoPETs 2024(4), pp. 61–79 [@gupta2024sigma] | Function secret sharing and protected decoder operations |
| FuseFSS | arXiv:2606.09551v1 [@ma2026fusefss] | Fused function secret sharing |
| BumbleBee | NDSS 2025 final paper [@lu2025bumblebee] | Two-party transformer protocols and conversions |
| PUMA | [arXiv:2307.12533v3](https://arxiv.org/abs/2307.12533v3) | Three-party replicated arithmetic |
| NEXUS | NDSS 2025, DOI 10.14722/ndss.2025.230868 [@zhang2025nexus] | Non-interactive encrypted transformer inference |
| THOR | ePrint 2024/1881, reviewed revision [@moon2024thor] | Homomorphic transformer operations |
| CacheMir | [arXiv:2602.11470v1](https://arxiv.org/abs/2602.11470v1) | Encrypted autoregressive state |
| ROSETTA | [arXiv:2609.16915v1](https://arxiv.org/abs/2609.16915v1) | Encrypted kernels and scheme conversion |

**Selected sources.** This table defines the source contracts. Section 3 compares
PLLM adaptations on a common decoder workload.
Each row needs an independent PLLM implementation faithful to its selected source.
Substantial protocol, numerical, state, security, or execution changes need author
approval. CPU ports and common-Qwen extensions keep their declared differences
from original-paper validation.

| Evidence class | Result scope |
| :--- | :--- |
| End-to-end adaptation | The SDK completes inference for a specified checkpoint and workload with the adaptation's contract. |
| Component reference | A bounded mechanism gives results that agree with its oracle and costs for its specified scope. |
| Analytical or blocked reference | The record gives a construction, a cost limit, or a rejection. It gives no completed serving measurement. |

Each method contract maps source equations and code to numerical rules, roles,
state, setup, output disclosure, and acceptance. Upstream software supplies
specifications or independent oracle inputs, not runtime dependencies. Complete
coverage includes source-defined input/frontend, protected computation, declared
output, and failure/lifecycle behavior, including each method's own state checks.
Token feedback and persistent decoder state apply only where the selected
generation contract requires them. A component result cannot qualify a complete
source system. Section 3 instead measures a complete SDK request for each
declared adaptation, including cases that replace only one operation.

Later bounded implementations include Maverick’s two-batch raw-field protocol owner, SIGMA’s local four-lane LayerNorm, NEXUS’s explicit row-head binary64 reference, THOR’s artifact-call clear FFN, BumbleBee’s clear coefficient phase, CacheMir’s public DAG analysis, and ROSETTA’s coefficient reference. Their distinct execution scopes and correctness evidence are recorded in [the claim-to-evidence matrix](CLAIMS-AND-EVIDENCE.md#framework-claim-to-evidence-matrix). These are component or analytical references, not reproductions of complete author systems or encrypted decoders; the combined regression at `98bedd49` does not change that classification.

The retained historical evidence includes a common-Qwen trained-checkpoint GKM response through the
ordinary SDK and benchmark. Its declared source-derived arithmetic uses signed
16-bit weights, 11 fractional bits, and arithmetic modulo $2^{64}$.
This numerical contract differs from prepared W8A8. Request-end verification
precedes accepted output.

Generated PUMA and FuseFSS compositions supply older integration controls.
Section 3 gives newer trained requests for different prepared SDK adaptations
of these two methods. Original-model validation and source-system comparison
remain open.

The historical complete-request result and separately recorded state-control PASS retain their bounded execution identities; current-source, fault, quality, and security qualification remain UNKNOWN. The common-Qwen result does not establish original-Llama validation. Existing pointers to the complete-request benchmark and companion report, and to the separate state controls, are retained in the [claim-to-evidence matrix](CLAIMS-AND-EVIDENCE.md#framework-claim-to-evidence-matrix).

Earlier controls cover six mechanism families. They include Slalom-derived
verification, SmoothQuant equalization, gated operators, function secret sharing,
embedding packing, and encrypted softmax [@xiao2023smoothquant;
@islam2024compact; @santos2024curl; @heath2024logrow; @lin2024fastquery].
Their historical replay passes 46 tests, with 116 exact integer outputs and eight
approximate encrypted outputs across ten bounded operator/replay pairs.
The 26 child-process identities agree before and after those tests.

These controls keep their declared deviations. Compact uses dyadic polynomial
intervals, Curl uses exact replacement rescaling, and the LogRow reference keeps
a larger one-hot setup. LogRow's source locator is Section 5, Construction 1,
and Figures 3--5, not its Section 6 cost accounting. The failed two-byte
equalization assertion remains separate from the later frame-aware repair.
`paper/IMPLEMENTATION-EVIDENCE.md` records the controls and original evidence.
They do not satisfy the ten-method acceptance gate.

# Appendix G: complete campaign and measurement protocol

## G.1 Matched SDK request accounting

Table 1 uses `response.ttft`, `request.0.full`, `client.cold_cpu`,
`client.peak_rss`, and `network.covered_body_bytes`. Accepted throughput is the
reported accepted output count divided by `request.0.full`. Streaming decode
rate remains in each report that measures it.
The tier uses the unrounded `process.peak_rss` through target finalization.
It equals `client.peak_rss` in these reports.
Online bytes come from `online_all_link_serialized_body_bytes` in the run's
topology ledger. The ledger identifies the covered links and phases.
The output audit checks the response digest and the plaintext transfer counters.

The prepared baseline includes 205.81 MB in its startup body counter. The
coupled boundary records 69.07 MB at startup and includes both boundary worker
links. Its setup-inclusive count includes boundary admission and retirement.
The prepared ledger omits the evaluator links in Maverick, NEXUS, THOR, and CacheMir.
The delegated ledger covers the two worker links. It omits model descriptors,
monitoring requests, and cold checkpoint distribution. For SIGMA, it includes
a 124.84 MB client bundle separately from online bodies. The two ledgers do
not measure all-link TCP streams or physical-wire traffic.

## G.2 Requirements for a broader comparison

A comparison cell fixes source, numerical track, privacy class, workload,
sampling, output allowance, lifecycle, hardware, provider budget, network, and
instrumentation. Replicates use fresh processes within that cell. Changed
arithmetic needs a predeclared quality criterion, not an assumed W8A8 identity.
Original-model validation and the common-Qwen generation extension remain separate,
with distinct graph, numerical, state, and acceptance contracts.

Reports record configuration, source, and installed-build identifiers without
private prompts, token IDs, masks, or credentials. Salted prompt-cohort identifiers
match workloads within one benchmark invocation, not across independent
invocations. Source-present cold, warm-public with fresh private material, and
source-cold deployment keep different cost windows.

Measurements use different windows for online execution, request work with setup,
and cold-first process lifecycles. Aggregate CPU includes the client and all
measured roles, with Preparation, through the specified interval. Communication
counts distinguish covered application bodies from directed TCP streams. Decode
throughput divides the $N-1$ tokens after the first by their execution time.

Each directed transfer counts once in all-link traffic. Phase totals must
reconcile with the declared request window, with unclassified bytes visible.
The phases are public setup, private preparation, prefill, decode, and cleanup.
Request setup and inter-step gaps remain explicit where the observer separates
them. Physical-wire traffic remains outside these counters.

The campaign will report instance counts, per-instance peaks, phase peaks, and
simultaneous aggregates by role, host, and complete provider deployment. For
process set $G$, sampled aggregate RSS is $\max_t\sum_{i\in G}\mathrm{RSS}_i(t)$.
The sum uses one observation vector before selection of the maximum across
replicates. Independent lifetime peaks cannot supply this statistic.

The local lifecycle observer supplies phase and ownership measurements where
the runtime supports them. Its sampled sums can miss short peaks and count
shared pages twice. Device memory and remote-host measurements remain
unavailable. Filesystem cache and private files keep separate scopes.

Appendix A keeps archived repository case studies [@pllm2026] with their archived
workloads and measurement scope. These studies help select the evaluation
questions. They do not supply missing replicates or controls for a new
publication cohort.

Before a broader comparison, specify quality margins, workloads, thread limits,
provider capacity, link delay, cache policy, and rules for exclusions. Report
paired changes and uncertainty within matched cells. Report unsupported,
admission-blocked, timed-out, and rejected attempts separately.

Some delivery contracts disclose only final token IDs. That output can give
token agreement but cannot give errors in logits that the method does not
disclose. Compare with the declared clear computation and with an independent
model reference. Keep the supported tokenization and sampling policy constant.

## G.3 Historical benchmark results

The historical tier study gives 24 client samples across eight recipes for a
150-input, eight-output workload. The three other boundary cohorts at 150+8,
150+32, and 150+64 share one recorded build but use distinct salts and workloads.
Each retains its own cohort commitment and samples.

`paper/artifacts/historical-results-v1.json` contains the full source hashes,
replicate vectors, all seven primary metrics, and paired changes.
`paper/HISTORICAL-RESULTS.md` gives the historical tables and their limits.
None of these cases supplies a sample for Table 1.

# Appendix H: reproduction and remaining evidence

PLLM is alpha software with the distribution name `pllm.run` and the Apache-2.0
license. Its Python import and command are `pllm` [@pllm2026]. The source and build
identities for publication can change. The artifact index identifies an earlier
reviewed archive. It does not identify the execution
revision of each historical measurement.

Use the ordinary benchmark report with its versioned experiment definition.
Table 1 uses the common checkpoint revision in Listing 1 and local model files.
`examples/benchmarks/qwen_paper_sdk.py` supplies the matched GKM, SIGMA, PUMA,
and coupled-boundary commands. The boundary arm runs the prepared baseline and
the coupled case with the same prepared body and an 8 GiB admission budget.
The PUMA arm runs its prepared control and clipped-softmax case.
`examples/papers/runnable/README.md` gives the other seven commands.
Use `HF_HUB_OFFLINE=1`, `OMP_NUM_THREADS=1`, and `VECLIB_MAXIMUM_THREADS=1`.

```sh
mkdir -p target/paper-sdk
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for arm in gkm sigma puma boundary; do
  uv run --no-sync python -m examples.benchmarks.qwen_paper_sdk "$arm" \
    --output "target/paper-sdk/$arm.json"
done
for method in fusefss maverick bumblebee nexus thor cachemir rosetta; do
  uv run --no-sync python "examples/papers/runnable/$method.py" \
    --output "target/paper-sdk/$method.json"
done
```

The source checkout with the matched adapter fixes is `e331233a`. The original
adaptation reports are local outputs under `target/paper-comparison.vVLOmbcB/`.
Use `matched-gkm.json`, `matched-sigma.json`, the `clipped` case in `sdk-puma.json`,
and `sdk-<method>.json` for the other adaptations. The baseline and coupled
boundary come from `target/qwen-sdk-boundary.KFqrWz7o/matched-boundary.json`.
The repository contains the experiment definitions.

Standard uv/Maturin commands build the wheel. Tests of an installed wheel disable
checkout import precedence with `pytest -o pythonpath=`. `CONTRIBUTING.md` gives
the build procedure. Historical reports keep their original builds and failed
attempts. Git history supplies old source versions, without copied source trees
or new receipt collections.

**[P1-E/A1: publication release.]** Freeze the release, experiment definitions,
ordinary reports, and source-acquisition instructions. Independent reproduction,
claim review, author approval, and PDF inspection remain open. Build success is
not evidence of scientific completion.

Compiler tests and one-use material management apply implementation rules.
They do not give a composable privacy proof. Local child processes give no evidence of
non-collusion or independent operation. Local access-link emulation does not
measure Internet latency. Application bodies and TCP streams do not give full
physical-wire traffic. Resource tiers give no evidence of model quality or protection
against arbitrary malicious parties.

The CPU study does not reproduce source GPU performance. No current result
gives GPU capacity, price, energy, Internet deployment, or independent
cryptographic review.

# References
