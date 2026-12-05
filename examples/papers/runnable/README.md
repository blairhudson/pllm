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

Install the `quality` extra (PyTorch and Transformers) for the local operator
examples and the `he` extra (TenSEAL) for the five BFV/CKKS examples. For a
local checkout, `uv sync --locked --no-install-project --extra quality --extra he`
before installing the native build sets up both. Runs use the cached model
offline and write an ordinary JSON report to a new file:

```sh
mkdir -p target/paper-examples
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 \
  uv run --no-sync python examples/papers/runnable/fusefss.py \
  --output target/paper-examples/fusefss.json
```

Replace `fusefss` in both places with any file stem below. Use the fixed public
prompts: the local operator reports include the prompt and generated text.
You can copy any script out of the repo and run `python /path/to/script.py`
with the same installed dependencies and cached checkpoint.

| Example | What runs | Execution boundary |
|---|---|---|
| [GKM](gkm.py) | Two workers perform Q11/ring64 linear operations. The client verifies before releasing either token. | Full PLLM request; workers receive shares; the client holds clear KV and nonlinear state. |
| [PUMA](puma.py) | Clipped softmax vs. ordinary softmax in matched prepared W8A8 requests. | Full PLLM request; the trusted client applies softmax, and prepared masking relies on non-collusion. |
| [FuseFSS](fusefss.py) | Secret-shared floor rescale and sign on 32 gated MLP channels. | Local operator; the dealer and evaluators run in process. |
| [SIGMA](sigma.py) | Masked-wire Q12 gated SiLU in the two-worker decoder. | Full PLLM request; workers handle masked/shared data and the trusted client holds the remaining decoder state. |
| [Maverick](maverick.py) | Coded delegation for the complete first-layer query projection. | Local operator; no separate service. |
| [BumbleBee](bumblebee.py) | BFV lookup and coefficient repacking for every embedding feature. | Full prepared PLLM request; the trusted client holds the public embedding table, selects the vocabulary block, and evaluates the encrypted lookup. |
| [NEXUS](nexus.py) | Repeated-squaring CKKS softmax on the first head of layer zero. | Full prepared PLLM request; the client range-fits clear scores and evaluates CKKS locally. |
| [THOR](thor.py) | Square/normalize CKKS softmax on the first head of layer zero. | Full prepared PLLM request; the client range-fits clear scores and evaluates CKKS locally. |
| [CacheMir](cachemir.py) | Encrypted interleaved K/V persists across prefill and decode for two features of two heads in layer zero. | Full prepared PLLM request; the client evaluates CKKS and retires its cache with the response. The fifth token crosses both packing boundaries. |
| [ROSETTA](rosetta.py) | BFV affine reciprocal lookup on the first head of layer zero. | Full prepared PLLM request; the client computes and encodes denominators and evaluates BFV locally. |

The eight full PLLM requests run separate local roles and keep the prompt at
the trusted client under their respective protocol assumptions. Co-location
doesn't demonstrate non-collusion. GKM and SIGMA need several GiB of host
headroom, and SIGMA can take many minutes. Normal admission and timeout checks
apply. Each script defines its own PLLM composition. BumbleBee, NEXUS, THOR,
CacheMir, and ROSETTA use a four-token literal prompt and two output tokens.
Their encrypted operators run during prefill and cached decode. The rest of
attention uses ordinary client arithmetic, and providers see the normal
prepared masked projection traffic. CacheMir's encrypted slice stays with
the response and cannot be restored from a full-K/V snapshot. BumbleBee's
vocabulary block and offset stay inside the client.

The two operator examples use a trusted local Transformers decoder. Each
feeds the first generated token back through the live PLLM operator to produce
a second token and checks the operator against a numeric reference. On this
prompt, the recorded runs generated ` jumps over`, matching the FP32 control.
No prompt is sent to a remote service; these runs do not establish private
serving for those two methods.

See [recorded results and limitations][results] for the measured runs.

[qwen]: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/7ae557604adf67be50417f59c2c2f167def9a775
[results]: ../../../docs/evidence/framework-study/README.md#all-ten-adaptations-on-qwen25-05b-instruct
