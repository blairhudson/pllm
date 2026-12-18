# Public embedding precomputation for sustained private feedback

`SustainedFeedbackPlan(precompute_embeddings=True)` removes first-layer
pre-attention RMSNorm and QKV projection after the first decision pair. The
first pair still processes the private prompt through the ordinary shared
path. For later pairs, each party uses its resident decision share to apply
the public affine maps `E0 + bit · (E1 − E0)` for the raw residual and
`QKV0 + bit · (QKV1 − QKV0)` for the projected row. Both candidate rows are
still evaluated, and the existing commit selects the corresponding KV.
The public candidate table is immutable and its fingerprint is bound to the
first one-use commit operation. No additional peer exchange or dealer
material is needed for the affine maps.

## Matched result

Two prompts, two replenish cycles per arm per prompt, six decisions per
response. Both arms use the generated two-layer width-four decoder,
shared-prefix attention reuse, compact score and indexed reciprocal lookups,
exact RMSNorm tail fusion, and `wide_fused` preparation. Dealer delivery
and peer exchanges use paced TCP at 30 ms RTT and shared per-party limits of
100 Mbps download / 40 Mbps upload. All tokens and every committed KV prefix
matched the independent integer oracle in both arms and both cycles. The
sequences `[0, 1, 0, 1, 0, 1]` and `[1, 0, 1, 0, 1, 0]` exercise both incoming
continuation bits. The SDK checked opened words and exchange counts against
the admitted schedule, exhausted both inventories, and retired both
connections before replacing inventory during idle time.

| Decisions | Peer exchanges | Floor/lookup openings | All opened words | Floor FSS keys / party | Lookup records / party | Combined key bytes / party | Peer TCP bytes, both directions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–2 | 56 → 56 | 602 → 602 | 1,196 → 1,196 | 390 → 390 | 32 → 32 | 127,707 → 127,707 | 44,434 → 44,740 |
| 3–4 | 56 → 49 | 634 → 544 | 1,468 → 1,330 | 414 → 354 | 40 → 40 | 136,169 → 119,789 | 49,004 → 43,700 |
| 5–6 | 56 → 49 | 670 → 580 | 1,744 → 1,606 | 438 → 378 | 52 → 52 | 145,487 → 129,107 | 53,514 → 48,182 |

Baseline → precomputed. Combined key bytes include lookup keys and direct
tables. First-pair frames carry the table fingerprint in the commit operation
ID, adding 306 TCP stream bytes across both directions. Per admitted
inventory, dealer payload fell from 482,619 to 444,387 body bytes per party,
including keys and tables of 409,363 → 376,603 bytes per party. Both
inventories stayed within the unchanged 16,384 floor/lookup opening,
2 MiB key, and 8 MiB body caps.

| Incoming continuation bit | Mean online seconds, pair 1 | Pair 2 | Pair 3 | Mean dealer delivery seconds | Full-cycle tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.959 → 0.985 | 0.953 → 0.852 | 0.957 → 0.860 | 0.238 → 0.207 | 1.912 → 2.034 |
| 0 | 0.972 → 0.997 | 0.965 → 0.883 | 0.977 → 0.863 | 0.223 → 0.211 | 1.881 → 1.997 |

Full-cycle time includes each stock refill. Dealer delivery averages include
the initial fill and both replacements. Public plan construction, validation,
and table binding cost **55 µs median** (54 µs minimum, 101 local samples) and
produced 16 signed QKV words (128 bytes at 8 bytes per word). This public
one-time cost is outside the per-cycle WAN timings. These are measurements
of the generated decoder only.

## Reproduce

With the native PLLM extension available to the checkout Python (native
arithmetic, score, point preparation, and WAN pacing):

```sh
PYTHONPATH=python .venv/bin/python -m examples.benchmarks.client_light_shared_embedding_precompute \
  --decisions 6 --cycles 2 --native-threads 4
PYTHONPATH=python .venv/bin/python -m pytest -q tests/test_shared_embedding_precompute.py
```

The recorded run used the checkout Python sources and the extension already
installed in `target/native-score-installed/pllm`:

```sh
PYTHONPATH=python .venv/bin/python -c '
import pathlib, pllm, runpy
root = pathlib.Path("target/native-score-installed/pllm").resolve()
pllm.__path__.insert(0, str(root))
import pllm._native as native
assert pathlib.Path(native.__file__).parent == root
pllm.__path__.pop(0)
runpy.run_module("examples.benchmarks.client_light_shared_embedding_precompute", run_name="__main__")
' --decisions 6 --cycles 2 --native-threads 4 > target/shared-embedding-precompute-rtt30-6.json
```

Validation: seven focused tests passed, including mismatched public table,
replacement prompt, and injected failure at the specialized KV commit.
The earlier six focused cases plus `test_shared_sustained.py`,
`test_shared_prefix.py`, `test_shared_feedback_probe.py`, and
`test_shared_layer_probe.py` passed together (30 tests).
