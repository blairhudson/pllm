# Paper experiments

Start with the [ten runnable Qwen examples](runnable/README.md): one standalone
file per paper, with the execution and prompt-privacy scope for each. The
canonical declarations and historical experiments below have different scopes.

## Canonical benchmark sources (desired contracts first)

The ten canonical benchmarks are one source each:
`examples/papers/gkm.py`, `examples/papers/puma.py`,
`examples/papers/fusefss.py`, `examples/papers/sigma.py`,
`examples/papers/maverick.py`, `examples/papers/bumblebee.py`,
`examples/papers/nexus.py`, `examples/papers/thor.py`,
`examples/papers/cachemir.py`, and `examples/papers/rosetta.py`.
Each declares `benchmark_experiment()` and `main()`. Write these desired sources
first, then implement the framework backwards from their explicit contracts.
Existing `experiment()` helpers and variant compatibility remain supported;
older resource-quote, smoke and campaign scripts remain auxiliaries, not extra
canonical benchmarks. The historical sections below retain their original scope
and results; this section claims no reruns.

Canonical declarations use explicit primitive `Pipeline` composition, not profiles,
whole-decoder shortcuts, all-regions components or `PaperRunner`. Execution and
measurement belong to the shared `pllm.benchmark` runner, not per-paper runners.
Many planned primitive references still reject in the resolver: source written
does not mean every method binds, executes, has measurements or qualifies security.
Unknown HE parameter authority is explicitly `None` / **UNRESOLVED**, never an
implicit default or a passing qualification.

For runnable CacheMir and ROSETTA operator experiments, see
[encrypted cache and affine lookup](../../docs/evidence/framework-study/README.md#encrypted-cache-and-affine-lookup).
The operator runs use generated inputs; the canonical files declare full model workloads.

All ten canonical benchmark factories now instantiate capability-typed SDK classes
with named parameters instead of raw IDs. This completes source migration, not
executable or qualified implementations of ten methods:

```python
from pllm.operators import F32RmsNorm
from pllm.nonlinear import F32Activation

F32RmsNorm(epsilon="source")
F32Activation(function="source")
```

Existing IDs and internal serialization are unchanged. Registry entries describe typed
configuration, not executors; constructors prove neither protected coverage nor source
authentication, funding, or security.

All ten use shared `common.benchmark_arguments`. Response benchmarks default
`--prompt` to `hi`, `--max-input-tokens` to 32 and `--max-new-tokens` to 2, with
one response and one request. THOR/NEXUS forward benchmarks do not expose
`--prompt` or `--max-new-tokens`. Sampling defaults are one process, one repetition
and zero warmups. Optional `--model-path` selects an offline local override;
no fabricated model pin or forced Qwen NSP source. Omitting `--memory-bytes`
retains the normal 512 MiB allowance; an explicit value overrides that allowance
subject to normal SDK limits. Neither funds nor authorizes a run or guarantees
admission. Default `--output` is
`target/paper-benchmarks/<paper>.json`.

FuseFSS explicitly keeps 1 request / 15 input tokens / 1 new token; do not raise
the 16-token sequence cap. Maverick keeps 1 / 8 / 8 as a held extension, not a
paper reproduction. THOR and NEXUS forward targets require both
`--model-path LOCAL_CHECKPOINT` and `--forward-inputs JSON_MAPPING`.
THOR requires strict `BertForNextSentencePrediction` metadata and two logits;
NEXUS uses actual `SourceMetadata` head labels, not an assumed NSP head.
The thin shared `BenchmarkTarget.forward` → public `benchmark(target)` overload is
authored but unvalidated; it delegates to the existing runner. Complete primitive
bindings, source availability and admission remain backward dependencies; this is
not benchmark or test execution evidence.

Help entry points from the repository root:

```sh
python examples/papers/gkm.py --help
python -m examples.papers.gkm --help
```

One example invocation only; **unexecuted, not automatically authorized**, and
subject to implementation, source availability and ordinary admission:

```sh
python examples/papers/gkm.py --prompt hi --max-input-tokens 32 --max-new-tokens 2 --output target/paper-benchmarks/gkm.json
```

Work backwards from each source: public descriptors, resolver and numeric/trust/
source coverage → real primitive owners, scheduler, material, state and transport
→ shared benchmark validation. A declaration alone closes none of these gaps.

### GKM canonical measurement — 2026-11-10

The canonical 17-component target in `gkm.py` completed one cold public
`pllm.benchmark` native CPU loopback sample on 2026-11-10, using the offline-pinned
`Qwen/Qwen2.5-0.5B-Instruct` checkpoint at revision
`7ae557604adf67be50417f59c2c2f167def9a775`. The sample used one process, one
repetition and zero warmups, with 30 actual input tokens and 2 output tokens
within the declared 1-request / 32-input-token / 2-output-token budget. Response
time was 108.985 seconds. The benchmark result completed, but the response was
incomplete solely because of the `max_output_tokens=2` cap; this is not an EOS
or full-answer completion claim.

The admission estimate was 9,578,657,520 bytes, including a 25% margin, within
an explicit GKM-only 10 GiB allowance. This allowance was not a hard RSS limit.
Ordinary source and resource admission can refuse another run.

The ordinary report, `target/paper-benchmarks/gkm-canonical17.json`, is ignored
local output and is not distributed. This sample establishes bounded execution
and measurement only, not independent trained numerical or state equivalence,
privacy or security qualification, or validation of subsequent source changes
or work in progress.

## Historical experiments and results

Each implemented method is a small Python `Experiment` factory. Model and budget
come from `common.py`; public inputs come from `prompts.json`. Change those shared
inputs to repeat the study on another supported checkpoint. Factories also accept
`model` and `budget` in ordinary Python.

From the repository root, with PLLM and its `quality` extra installed:

```sh
python -m pllm benchmark run \
  --experiment examples.papers.gkm:experiment \
  --experiment examples.papers.prepared:experiment \
  --factory --trust-python --backend native --temperature 0 \
  --prompt-sequence-file examples/papers/prompts.json \
  --max-output-tokens 8 --warmups 0 --repetitions 3 \
  --isolate-candidates --output results.json

python -m pllm benchmark quality \
  --experiment examples.papers.gkm:experiment \
  --experiment examples.papers.prepared:experiment \
  --factory --trust-python --prompts-file examples/papers/prompts.json \
  --reference-storage streamed --decode-steps 3 --output quality.json
```

The default source is an offline, revision-pinned Hub snapshot. Set `MODEL` to a
local `Model.path(...)`, or set `local_files_only=False` in `common.py` for the
initial Hub download. Normal SDK source and memory admission apply. Add
`--preflight-only` to `benchmark run` to check available host memory first.

`benchmark run` measures the selected runtime and reports its usual resource,
traffic and latency metrics. GKM buffers output until verification, so streaming
decode throughput is unavailable. Its Q11 numeric profile differs from W8A8;
the ordinary comparison rules retain that distinction.

`benchmark quality` uses the same source and token cohort for all candidates.
The first candidate supplies the shared decode trajectory. GKM runs its actual
two-worker protocol and releases logits only after final verification; prepared
candidates use their existing clear-kernel numeric diagnostic. Quality reports
contain aggregate agreement and error, not serving costs or private payloads.

For one ordinary SDK response attempt, use the public Experiment facade:

```python
from pllm import benchmark
from pllm.metrics import Sampling, Scenario
from examples.papers.gkm import bounded_response

run = benchmark(
    bounded_response(),  # 1 request, at most 32 input / 2 output tokens
    scenario=Scenario.cold(max_output_tokens=2),
    inputs={"prompt": "Hello"},
    sampling=Sampling(processes=1),
    output="target/gkm-response.json",
)
```

GKM now declares its existing five Pipeline slots explicitly: decoder-capacity
open-weight delegation, one-thread CPU, published linear verification, two online
delegation roles and full client-local KV. Full/seeded arithmetic, source pins,
budgets and profile identity are unchanged. Factories remain declarations, not
paper-specific runners. This first facade/declaration slice does not establish
new semantic component bindings or complete the ten-method migration.

`examples.papers.gkm:composed_bounded_response` opts into nine explicit slots:
the same five plus `TwoShareInput`, `VerifiedPublicF32Lookup`,
`ClientF32DecoderRegions`, and `Q11I16Ring64Boundary`. It reuses the bounded
response Experiment, deployment and budget; no paper-specific engine is added.
This is an opt-in declaration, not qualified or executed-paper evidence. Legacy
factories/defaults stay unchanged. Explicit composition changes configuration,
composition and SDK pins; old/new peers intentionally cannot mix. Source
pre-specialization and arithmetic contracts remain unchanged. Read-only native
operator codes grant no execution/completion credit. The client bridge adds a
65,536-byte transient estimate before the existing memory margin (81,920 bytes
at 25%); this is not a physical RSS bound or native retained allocation.

The facade resolves configuration (including native validation) before the
shared measurement runner; this is not full source admission. Omitted sampling
still means three fresh processes, one repetition, zero warmups, 300-second
worker timeout, one thread and 512 MiB admission allowance. Each process gets
the Experiment request envelope, not one study-wide allowance. The explicit
single-process example is not a measured or guaranteed-admitted run; this
checkpoint may exceed the unchanged 512 MiB default. Sampling caps do not fund
or guarantee admission, and `TargetBudget` thresholds do not reserve resources.
Omitted build uses the current interpreter's `BuildRef()` without an expected
digest; the existing runner observes/checks build mutation, with no automatic
capture. `BenchmarkRun.complete` records every attempt, not universal success or
paper qualification. Response/output/finite checks are not an independent
checkpoint oracle; use the separate quality route above for source fidelity.

### Completed quality smoke

The [ordinary CLI report](../../docs/evidence/gkm-sdk/quality-smoke.json) records
the three shared prompts, with 5/4/11 input tokens and three same-token decode
steps each. GKM matches all 3 prefill and 9 decode reference selections; prepared
W8A8 matches 2/3 and 9/9. Worst absolute prefill/decode logit errors are
1.187/1.865 for GKM and 3.467/6.121 for W8A8. This small diagnostic does not
qualify task accuracy, complete state equality or serving performance.

The completed invocation used the shared factories and requested zero additional
memory margin:

```sh
python -m pllm benchmark quality \
  --experiment examples.papers.gkm:experiment \
  --experiment examples.papers.prepared:experiment \
  --factory --trust-python --prompts-file examples/papers/prompts.json \
  --reference-storage streamed --decode-steps 3 \
  --memory-safety-margin-percent 0 --output quality.json --format json
```

## Broader GKM source-model quality

`gkm_quality.py` reuses the approved full/seeded GKM factories, pinned offline
Qwen checkpoint, one-thread CPU, two workers, final verification, and unchanged
32-request/64-input/8-output budget. It uses the existing twelve public prompts
below, not a downloaded dataset. From the repository root in the matching
installed environment with the `quality` extra and checkpoint already cached:

```sh
python -m pllm benchmark quality \
  --experiment examples.papers.gkm_quality:experiment \
  --experiment examples.papers.gkm_quality:seeded \
  --factory --trust-python \
  --prompts-file benchmarks/research/data/paper-quality-prompts.json \
  --reference-storage streamed --decode-steps 3 \
  --memory-safety-margin-percent 25 \
  --output docs/evidence/gkm-quality-public-v1.json --format json
```

This is one invocation: full sharing supplies the common greedy decode tokens,
and both candidates and the independent reference consume those same token IDs.
The harness checks actual tokenization/source locks and enforces admission without
truncation or fallback. Each GKM prompt requests four selections and accepts only
after request-end verification. The existing adapter can then observe full logits
for agreement/error metrics. It does not measure KV parity or streaming decode.
An ID-only candidate supports top-1 agreement only, with logit metrics unknown.

GKM uses nearest-even scale-2048 i16/Q11 linears, ring64 products, original float32
lookup, and the declared client-float32 profile. The independent reference uses
the same checkpoint with eager Transformers FP32 operators and module-streamed
weights. This measures source-model fidelity, not exact Q11 equality. W8A8 is
neither the source reference nor a substitute GKM execution. Full/seeded sharing
keeps its distinct randomness assumptions. The ordinary report records actual
source locks, numerical profiles, token-cohort identities and supported metrics.
The command remains unrun here; this public diagnostic is not a held-out task
suite, serving-cost result, or publication qualification. Failures abort rather
than omit positions or create partial-cohort scores. Keep the output write-once.

## Implementation sequence

GKM and PUMA have executable paper factories. `puma.py` uses the same `MODEL`
and `BUDGET`; its current bounded admission rejects the common full-size Qwen
checkpoint rather than substituting a generated model. To exercise an admitted
source, call `puma.experiment(model=..., budget=...)`, save its ordinary Experiment,
and use the same gateway, `benchmark run` and `benchmark quality` entry points.
Generated-model SDK, gateway and benchmark controls live in
`tests/test_replicated_sdk.py`, `tests/test_replicated_interfaces.py` and
`tests/test_replicated_quality.py`.

PUMA keeps activations and token feedback shared across three workers. D9 requires
full-prefix recomputation for each fixed-count selection; only final token IDs
reach the client. Streaming first-token/decode rates and full-logit quality
metrics therefore remain unavailable. Peer-to-peer bodies are included in its
ordinary benchmark ledger. Its Q18 profile has its own numeric identity and
does not inherit GKM or W8A8 quality evidence. See the
[PUMA contract](../../docs/research/puma-truncation-reference.md#bounded-sdk-composition).
Top-1 quality uses fresh one-selection requests on the shared full prefixes.
Budget every measured position as a request and include decode tokens in the
input bound. Top-k recall and logit error stay unknown; this diagnostic does not
measure a single multi-output serving response.

For the separate PUMA-inspired adaptation on the ordinary prepared runtime,
`puma_prepared.py` compares client-local clipped softmax with the prepared W8A8
control. See the [SmolLM2 results and reproduction command](../../docs/evidence/framework-study/README.md#puma-inspired-clipped-softmax-on-prepared-pllm).

FuseFSS's selected 20-component composition passes ordinary SDK qualification on
a generated dense checkpoint. Its offline trained-model target remains planned
and unqualified; see the [completion plan](../../paper/methods/fusefss-completion-plan.md#current-generated-source-sdk-evidence).

Maverick, SIGMA, BumbleBee, NEXUS, THOR, CacheMir and ROSETTA still need
complete SDK compositions under their approved source contracts.
Their existing primitive references do not substitute for those decoders.
As each composition lands, add its factory here and use these same commands.
Current gaps are tracked in [the ten-method coverage table](../../paper/TEN-METHOD-COVERAGE.md).

Implement missing algorithms in reusable native/compiler/runtime components.
Extend shared benchmark metrics when needed. Paper files contain configuration;
the SDK owns execution, admission, measurement and report output.

## Matched Qwen3 client-memory campaign

`low_memory_qwen3.py` configures maintained prepared versus paged/prewarmed
execution of the same offline Qwen3-4B revision, explicit W8A8/prefix-f32 body,
full client KV, greedy sampler and state audit. Both arms commit all 71 uniform
one-use rows before readiness; refill is idle-only. Missing rows reject rather
than generate material during a response. Paging already committed public
artifacts is allowed. Source/compiler/privacy/host admission is unchanged.

`low_memory_qwen3_prompt.txt` is public text, not token-ID padding. The opt-in
cached-tokenizer test checks this exact asset with the production SDK normalizer,
chat renderer and tokenizer descriptor at revision
`1cfa9a7208912126459214e8b04321603b3df60c`, including stable config/tokenizer
hashes before/after. This is **tokenizer-only 64**, not accepted SDK usage or a
guaranteed eight-token completion. No instructions, tools, history, extra BOS or
thinking-mode override is supplied. Early EOS, unknown usage or actual counts
other than 64 input / 8 output fail ordinary strict runtime checks; no EOS
suppression or forced minimum length is used.

After the generic strict-count/Suite CLI and opt-in client-memory API changes
are installed, use the ordinary trusted zero-argument wrapper. Supply all four
public choices explicitly; nothing captures a build, chooses host memory, or
downloads a checkpoint on import. `BuildRef.capture()` can identify a previously
approved installed build; it does not build one. Select the allowance within the
unchanged ordinary 16 GiB ceiling and actual host/whole-topology admission.

```sh
export PLLM_LOW_MEMORY_BUILD_DIGEST='<approved installed BuildRef.expected_digest>'
export PLLM_LOW_MEMORY_BYTES='<explicit whole-topology byte allowance>'
export PLLM_LOW_MEMORY_PROCESSES='<explicit independent replicate count, 1..32>'
export PLLM_LOW_MEMORY_TIMEOUT_SECONDS='<explicit per-attempt timeout, at most 3600>'
python -m pllm benchmark run \
  --experiment examples.papers.low_memory_qwen3:cli_suite \
  --factory --trust-python --no-input \
  --prompt-file examples/papers/low_memory_qwen3_prompt.txt \
  --output target/low-memory-qwen3.json --format json
```

These placeholders must be replaced, not executed literally. One invocation
supplies one private salt/cohort and fresh isolated workers per arm/replicate;
do not combine separate CLI invocations. Suite configuration supplies count,
state, sampling and resource contracts; conflicting CLI overrides are rejected.
Output uses public `pllm.benchmark_run.v1`, **not** the legacy loopback/WAN schema.
Completion means every attempt has a record, not that any measurement qualifies.

Inspect owner-aware comparisons through the ordinary report. Keep whole-client
selections separate from the explicitly qualified root endpoint selection:

```python
from pllm.metrics import BenchmarkRun
from examples.papers.low_memory_qwen3 import CLIENT_MEMORY_METRICS, ROOT_ENDPOINT_MEMORY_METRIC

run = BenchmarkRun.load("target/low-memory-qwen3.json")
for metric in CLIENT_MEMORY_METRICS:
    print(run.compare("maintained", "paged-prepared", metric, minimum_reduction=10))

# Existing client.peak_rss, opt-in root-only endpoint qualification; no new metric.
print(run.compare("maintained", "paged-prepared", ROOT_ENDPOINT_MEMORY_METRIC))
```

Sampled owner sums are non-atomic estimates; maximum individual observations
are lower bounds, not group peaks. Only a qualified isolated client-group
birth-through-complete-retirement interval can establish a scoped reduction
bound. Missing helper/source-setup ownership or final per-member HWM remains
unranked; a live root snapshot is insufficient. Scalar availability budgets
remain unknown when telemetry is absent. Providers stay separately charged.
Keep source loading, client helpers, retained inventory and retirement in the
declared lifetime; never silently narrow it to the online/root-only window.
The separate endpoint selection requires fresh matched accepted-count/source/body/
trajectory evidence, retired owners and birth-bound membership containing exactly
the root and no helpers. It compares genuine `RUSAGE_SELF` RSS HWM from process
birth through the report endpoint, including client prewarm/paging work inside
that window. It excludes later report serialization/exit and outside-role
provider/controller/parent-source costs; it is neither a complete post-exit
lifetime nor physical/private used RAM. Missing/conflicting ownership or endpoint
evidence stays unranked, never falls back to the raw legacy selector, and never
replaces an unavailable group interval. A provider-inflated `wait4` family maximum
remains upper-only; sampled sums never become point peaks. Endpoint ratios report
`reduction_status="not_established"`, including ratios at or above ten.
The historical 8.25 GiB estimate and 0.83 GiB target are not measured RSS.
**No accepted 64/8 campaign or tenfold memory reduction has been measured here.**
