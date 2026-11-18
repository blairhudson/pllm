# Pipeline benchmark examples

## Bounded paper-related primitives

`paper_primitives.py` measures one fixed public-fixture primitive, not a full
model or paper reproduction. For full-model workloads, use the Experiment route
below; legacy/canonical paper scripts are separate and unchanged.

```bash
python examples/benchmarks/paper_primitives.py --list
mkdir -p target/primitive-benchmarks
python examples/benchmarks/paper_primitives.py --paper maverick --output target/primitive-benchmarks/maverick-new-run.json
```

`--list` and `--help` import no SDK. Future invocations explicitly reject inherited
`PLLM_HOST_SOURCE_CONFIG` (even empty) before SDK imports; never silently unset it.
Public fixtures require no Source owner or full-source prerequisite.

Ten source-defined labels cover nine shared cases. HE
cases need optional `pllm.run[he]` and its `_sealapi_cpp` backend; static listing
does not probe installed readiness. A false `tenseal_present` is not definitive
backend evidence. Existing missing-extra, backend, and admission exceptions
propagate; no automatic installation or replacement. Non-HE cases require no
optional HE backend initialization (Python encrypted adapter imports are allowed).
Neither listing, help, nor frontend import probes installed exports/backends.
Missing-export exceptions propagate unchanged, without fallback.

## Full-model Experiment route

Each YAML file defines one PLLM `Experiment`, containing one immutable `Pipeline`.
Compare candidates under the same workload with:

```bash
pllm benchmark run \
  --experiment examples/benchmarks/qwen-prepared-cpu-1.yaml \
  --experiment examples/benchmarks/qwen-prepared-cpu-4.yaml \
  --prompt "Explain private inference in one sentence." \
  --max-output-tokens 16 \
  --warmups 1 \
  --repetitions 3 \
  --output comparison.json \
  --save-best examples/benchmarks/top-performers/qwen-prepared.json \
  --force
```

The runner ranks candidates only when every measured run has the same model
fingerprint, input-token count, output-token count, token cap, and warm state.
`--save-best` writes the lowest-median-full-latency Experiment in canonical JSON.

The same candidate can be defined with the public Python SDK. Python targets are
explicit objects in `path.py:object` form and require opt-in because importing the
module executes local code:

```bash
pllm benchmark run \
  --experiment examples/benchmarks/qwen_prepared.py:cpu_4 \
  --trust-python \
  --prompt "Explain private inference in one sentence." \
  --max-output-tokens 16 \
  --warmups 1 \
  --repetitions 3 \
  --output benchmark.json
```

Compare both SDK-defined objects by repeating `--experiment` with
`qwen_prepared.py:cpu_1` and `qwen_prepared.py:cpu_4`.

Its `prepared_cpu(model, threads=...)` function is reusable across model IDs.
The named `Experiment` objects can also configure either provider role:

```bash
pllm serve inference \
  --experiment examples/benchmarks/qwen_prepared.py:cpu_4 \
  --trust-python \
  --host 127.0.0.1 \
  --port 8000
```

Use the same target with `pllm serve preparation` and that role's endpoint and
credentials. The Experiment binds the model and CPU threads; serve arguments
continue to own role networking and authentication.

The checked-in Qwen winner is the four-thread prepared pipeline. In its matched
single-host loopback run it reached median full latency of 5.229 seconds versus
7.886 seconds for one thread. This is local diagnostic evidence, not a portable
performance or security claim; rerun the candidates on each target system.

## Incremental network choices

`incremental_network.py` exports prepared prewarming, request-sized inventory,
one/two client layers, client attention, zlib and shared-prefix combinations as
ordinary immutable SDK `Experiment` objects. `conversation_contexts.json` is a
public fixed sequence of complete growing contexts. Preview:

```bash
uv run --no-sync pllm benchmark run --experiment examples/benchmarks/incremental_network.py:request_sized --experiment examples/benchmarks/incremental_network.py:attention_shared_prefix --trust-python --prompt-sequence-file examples/benchmarks/conversation_contexts.json --max-output-tokens 8 --warmups 0 --repetitions 1 --dry-run
```

Remove `--dry-run` to measure. Add other exported candidates with `--experiment`.
For single fresh prompts, omit the sequence file; measure eight and 32 output
tokens in separate cold/warm cohorts. Policies live in Pipeline `inventory` and
`delivery` slots; CLI flags remain available when a Pipeline does not bind them.

Use summed sequence bytes and setup-inclusive totals alongside per-run latency.
Client attention retains 87.69% of Qwen body linear MACs remotely but adds client
weights and a native snapshot; compression only affects cold delivery. Cache
reuse changes access patterns and benefits shared histories, not arbitrary new
prompts. Full wire, peak RAM, persistent disk and representative task quality
remain separate measurements.
