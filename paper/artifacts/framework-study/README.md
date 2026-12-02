# What transfers to a common open-weight workload?

2 December 2026. The [ten source contracts](../../methods/README.md),
[canonical Python recipes](../../../examples/papers/README.md), and
[coverage audit](../../TEN-METHOD-COVERAGE.md) identify which parts of each
method PLLM implements. Three examples illustrate the difference between a
trained request, a feasibility refusal and an operator experiment.

| Adaptation and rationale | Numerical, trust and output consequences | Highest evidence used here |
|---|---|---|
| **GKM on Qwen**: replace the original Llama checkpoint with the common Qwen checkpoint. Retain two workers, full sharing, public lookup, client-local decoder regions and request-end verification. | Q11 signed weights, checked ring64 linear computation and binary32 boundaries; tentative IDs are unavailable to the caller until verification. Neither original Llama quality nor malicious-worker security follows from a passing numerical test. | [Historical 4+2 trained response and ordinary report](../gkm-sdk/qwen-response.md); [separate quality smoke](../gkm-sdk/quality-smoke.json). On the current build, [size-eight linear core](gkm-linear.json): 24/24 outputs match the independent integer and binary32 oracle across three samples. |
| **PUMA with public weights**: use three replicated-share workers and `weights="public"` because both candidate checkpoints are published. Keep private token feedback and full-vocabulary selection. | Drops weight confidentiality. Qwen RMSNorm epsilon `1e-6` would encode to zero: use `2^-18`, keep each source-order multiplication/truncation and require bounds on all stochastic results ([numeric choices §3](../../reproduction-contracts/shared-profile-resolution.md)). This changes model numerics; quality needs a trained comparison. | No accepted trained request. The [four-lane raw ring product](puma-ring-product.json) matches independent multiplication modulo `2^64` on 12/12 outputs. It omits truncation and model execution. Its three local roles each send 32 logical payload bytes; no network transport was measured. |
| **FuseFSS-derived rescale**: isolate signed truncation and sign extension to compare fused/unfused evaluation on CPU. Keep floor and PLLM's ties-even extension in separate groups. | Trusted in-process dealer and two one-use evaluators. Signed 16-bit inputs, shift seven, 64 lanes; check rescaled value and original sign. No GPU, independent transport, general compiler or model-quality claim. | [All 12 controls](fusefss-shared-rescale.json): 384/384 integer outputs exact per configuration (three samples). For compact DCF with floor rounding, fusion cuts peer rounds from two to one and local frame bytes per direction from 668 to 334. Raw key payload **increases** from 41,088 to 59,776 bytes per evaluator. Median local online time was 0.240 ms unfused and 0.365 ms fused. |

### Trained workload decision

The executed GKM 4+2 response took 143.873 s (one historical cold sample),
including 87,227,888 covered application-body bytes across setup, online and
teardown. Client/worker A/worker B peak RSS was 1.78/1.68/1.68 GiB. These
measurements belong to that report's build and tokenization. No PUMA response
was accepted on that workload; throughput, quality, RSS and traffic for that
cell are **unmeasured**.

The [later canonical GKM recipe](../../../examples/papers/README.md#gkm-canonical-measurement--2026-11-10)
recorded 108.985 s for one cold request with **30 actual input tokens and two
outputs**, within the 32+2 budget. Its raw report was not distributed. Different
builds, token counts and reports preclude pooling those two GKM timings.

The config-only screen below used the ordinary runtime estimator on local
revisions `7ae557604adf67be50417f59c2c2f167def9a775` (Qwen2.5-0.5B-Instruct)
and `12fd25f77366fa6b3b4b768ec3050bf629380bac` (SmolLM2-135M-Instruct).
Numbers are estimated host bytes, excluding an independent oracle. Lengths are
capacities, not observed token counts.

| Checkpoint | Input + output | GKM | Public-weight PUMA |
|---|---:|---:|---:|
| Qwen | 4+2 | 9,548,961,600 | 2,601,779,200 |
| Qwen | 32+2 | 9,578,657,520 | Refused: 2,160,340 public lookup operations; limit 1,048,576 |
| SmolLM2 | 4+2 | 5,046,004,900 | 2,601,779,200 |
| SmolLM2 | 32+2 | 5,055,790,420 | 2,601,779,200 |

The PUMA estimate alone would give the wrong go/no-go decision. Historical
Qwen 4+2 attempts using trie lookup refused at layer-six RMSNorm before worker
launch; the compact publisher also has separate construction limits
([capacity and numerical evidence](../../methods/puma-feasibility.md)).
For SmolLM2, the ordinary replicated source admission on the as-cached 32+2
candidate stopped at `GKM unsupported source file: train_results.json` in the
shared inventory reader. This says nothing about the model's numerical fit.
An independently pinned, admissible inventory is needed before whole-program
cost, range checks or timing can be established. Neither model currently
supplies a matched pair. No local trained benchmark was rerun for this study.

### Reproduce the screens and operator measurements

From the repository root with the installed wheel and the pinned snapshot
available locally (`SNAPSHOT`, `MODEL_ID`, `REVISION`):

```sh
python -m examples.papers.decoder_feasibility "$SNAPSHOT" --model-id "$MODEL_ID" --revision "$REVISION"
python -m examples.benchmarks.paper_primitives --paper gkm
python -m examples.benchmarks.paper_primitives --paper puma
python -m examples.benchmarks.shared_rescale --bits 16 --shift 7 --lanes 64 --samples 3
```

Each operator report includes its configuration, implementation identities,
oracle, phase windows and exclusions. None is a serving benchmark. Next
qualification gate: admit the same locked trained source on both methods,
check accepted state and failure-before-publication, then measure balanced
replicates using the [comparison plan](../../FRAMEWORK-REWRITE-PLAN.md).

On the December wheel the focused GKM conformance and shared-rescale suites
passed 151 tests, with seven opt-in checkpoint cases skipped. A broader SDK run
had 39 failures: 36 failed-request lifecycle/readmission cases and three generated
nonzero-body PUMA cases refused on the propagated RMSNorm interval. These
failures remain open; the component reports do not qualify the serving runtime.
