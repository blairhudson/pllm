# Ten runnable paper adaptations

One standalone Python file per paper, all on the open-weight
[`Qwen/Qwen2.5-0.5B-Instruct` checkpoint][qwen] at revision
`7ae557604adf67be50417f59c2c2f167def9a775`. The examples use PLLM's runtime
and operators to reproduce the techniques listed below. They do not try to
hide model weights or reproduce each original paper's full system.

## Run an example

From the repository root, [install the checkout](../../../CONTRIBUTING.md#build-a-wheel)
with a release native build and cache the pinned checkpoint once:

```sh
uvx --from huggingface_hub hf download Qwen/Qwen2.5-0.5B-Instruct \
  --revision 7ae557604adf67be50417f59c2c2f167def9a775
```

Install the `he` extra (TenSEAL) for the five BFV/CKKS examples. For a local
checkout, use `uv sync --locked --no-install-project --extra he` before
installing the native build. Runs use the cached model offline and write an
ordinary JSON report to a new file:

```sh
mkdir -p target/paper-examples
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 \
  uv run --no-sync python examples/papers/runnable/fusefss.py \
  --output target/paper-examples/fusefss.json
```

Replace `fusefss` in both places with any file stem below. You can copy any
script out of the repo and run `python /path/to/script.py` with the same
installed dependencies and cached checkpoint.

| Example | What runs | Execution boundary |
|---|---|---|
| [GKM](gkm.py) | Two workers perform Q11/ring64 linear operations. The client verifies the full response before releasing tokens. The eight-token run uses `--output-tokens 8`. | Full PLLM request; workers receive shares; the client holds clear KV and nonlinear state. |
| [PUMA](puma.py) | Clipped softmax vs. ordinary softmax in matched prepared W8A8 requests. | Full PLLM request; the trusted client applies softmax, and prepared masking relies on non-collusion. |
| [FuseFSS](fusefss.py) | Secret-shared floor rescale and sign on 32 gated MLP channels in layer zero. | Full prepared PLLM request; the rescale dealer and evaluators run inside the trusted client. |
| [SIGMA](sigma.py) | Masked-wire Q12 gated SiLU in the two-worker decoder. | Full PLLM request; workers handle masked/shared data and the trusted client holds the remaining decoder state. |
| [Maverick](maverick.py) | RAA coded delegation for the complete first-layer Q/K/V projection. | Local evaluator receives public weights and masked field elements; the SDK verifies each claim before use. This is an uncertified reference on one trusted host. |
| [BumbleBee](bumblebee.py) | BFV lookup and coefficient repacking for every embedding feature. | Full prepared PLLM request; the trusted client holds the public embedding table, selects the vocabulary block, and evaluates the encrypted lookup. |
| [NEXUS](nexus.py) | Repeated-squaring CKKS softmax on the first head of layer zero. | The SDK max-shifts scores, floors at −16, and retains the decryption key. A local provider process evaluates the encrypted rows. |
| [THOR](thor.py) | Square/normalize CKKS softmax on the first head of layer zero. | The SDK range-fits scores and retains the decryption key. A local provider process evaluates the encrypted rows. |
| [CacheMir](cachemir.py) | Encrypted interleaved K/V persists across prefill and decode for two features of two heads in layer zero. | One local provider process owns the encrypted slice, appends rows, and reads it for attention. The fifth token crosses both packing boundaries. The process retires with the response. |
| [ROSETTA](rosetta.py) | BFV affine reciprocal lookup on the first head of layer zero. | Full prepared PLLM request; the client computes and encodes denominators and evaluates BFV locally. |

The PLLM requests run separate local roles and keep the prompt at
the trusted client under their respective protocol assumptions. Co-location
doesn't demonstrate non-collusion. GKM and SIGMA need several GiB of host
headroom, and SIGMA can take many minutes. Normal admission and timeout checks
apply. Each script defines its own PLLM composition. The bounded adaptations
use a four-token literal prompt and two output tokens. The selected operator
runs in prefill and cached decode; providers see the normal prepared masked
projection traffic. The CKKS provider runs on a local socket and receives public
evaluation keys and ciphertexts. It is separate from the prepared projection
workers. This demonstrates process separation within a trusted deployment.
CacheMir's encrypted slice stays with the response and
cannot be restored from a full-K/V snapshot. BumbleBee's vocabulary block
and offset stay inside the client. The FuseFSS example adapts one operator;
the separate [three-role decoder][fusefss-full] implements a wider private
arithmetic path.

See [recorded results and limitations][results] for the measured runs.

## Reproduce the SDK comparison

The [framework paper](../../../paper/manuscript.md#33-measurements) compares one
cold request per case: four prompt tokens and two greedy output tokens.
Install the checkout and cache the pinned checkpoint as above. Run from the
repository root:

```sh
mkdir -p target/paper-sdk
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for arm in gkm sigma puma; do
  uv run --no-sync python -m examples.benchmarks.qwen_paper_sdk "$arm" \
    --output "target/paper-sdk/$arm.json"
done
for method in fusefss maverick bumblebee nexus thor cachemir rosetta; do
  uv run --no-sync python "examples/papers/runnable/$method.py" \
    --output "target/paper-sdk/$method.json"
done
```

Use `prepared` from the `puma` report for the baseline and `clipped` from the
same report for PUMA. The SDK adapter fixes landed in `e331233a`.

Read first text, request time, client CPU, client RSS, and setup-inclusive
traffic from `response.ttft`, `request.0.full`, `client.cold_cpu`,
`client.peak_rss`, and `network.covered_body_bytes`. Calculate accepted tokens
per second using the accepted output count and full-request time. Online
traffic is `online_all_link_serialized_body_bytes` in the topology ledger.
Sum the named remote roles in `cold_first_response_cpu_seconds_by_role` for
remote CPU. Add `client_serialized_body_bytes` across the startup and measured
run ledgers for client-facing traffic. Subtract this from the covered total
to get bytes between remote roles. The prepared ledger and named-role CPU
counters omit the auxiliary evaluators for Maverick, NEXUS, THOR, and CacheMir.
Simultaneous aggregate remote RSS and disk metrics are unavailable in these
reports.
Tier uses unrounded `process.peak_rss` through target finalization, equal to
`client.peak_rss` in these reports. Check output digests and the plaintext
transfer counters before comparing measurements.

### Reproduce the separate Tied Vocabulary Offload study

With the same environment, run the paired local-table and TVO arms:

```sh
uv run --no-sync python -m examples.benchmarks.qwen_paper_sdk boundary --output target/paper-sdk/boundary.json
uv run --no-sync python -m examples.benchmarks.qwen_paper_sdk boundary --requests 16 --output-tokens 8 --output target/paper-sdk/session.json
uv run --no-sync python -m examples.benchmarks.qwen_paper_sdk boundary --requests 2 --output-tokens 8 --processes 3 --output target/paper-sdk/repeat.json
python examples/benchmarks/read_boundary_session.py target/paper-sdk/session.json
```

The [method paper](../../../paper/low-memory.md) uses its own paired baseline.
The reader also accepts the retained `boundary-session-16x8.json` and
`boundary-repeat-2x8.json` reports under `docs/evidence/framework-study/`.

[qwen]: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775
[results]: ../../../docs/evidence/framework-study/README.md#all-ten-adaptations-on-qwen25-05b-instruct
[fusefss-full]: ../../../docs/research/fusefss-sdk-reference.md
