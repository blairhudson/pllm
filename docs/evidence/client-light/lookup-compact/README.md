# Compact fused scores and indexed reciprocals

32 decisions use **569,764 lookup key bytes per holder** (51.8% below
1,181,120). Including shift shares, both lookup families use **574,700 bytes**.
This is opt-in for sustained binary feedback with reused prefix rows, fused
scores, and indexed reciprocals:

```python
plan = dataclasses.replace(plan, compact_lookups=True)
```

## Local measurements

[Ordinary benchmark output](local.json), one matched run on Apple M5 with four
native threads for score intervals, arithmetic floors, and Boolean prefix
preparation in both arms:

| Decisions | Version | Score keys | Indexed keys | Lookup body | Opened floors + lookups |
| ---: | --- | ---: | ---: | ---: | ---: |
| 16 | Baseline | 252,512 | 54,272 | 309,216 | 6,352 |
| 16 | Compact | 146,588 | 15,328 | 163,620 | 5,988 |
| 32 | Baseline | 971,200 | 209,920 | 1,189,056 | 15,776 |
| 32 | Compact | 534,700 | 35,064 | 574,700 | 14,276 |
| 48 | Baseline | 2,156,064 | 443,392 | 2,615,968 | 28,272 |
| 48 | Compact | 1,165,500 | 56,250 | 1,231,454 | 24,868 |

48-decision rows are unfunded schedule demand. Both exceed the unchanged
16,384-opening cap and issue no material.

| Decisions | Version | Full keys/holder | Full encoded bytes/holder | READY bytes/holder | Issue + encode | Expand/holder | Retire both | Scheduled exchanges |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | Baseline | 1,452,232 | 1,728,914 | 1,750,728 | 188 ms | 62–64 ms | 0.60 ms | 480 |
| 16 | Compact | 1,307,364 | 1,583,318 | 1,605,132 | 191 ms | 64–65 ms | 0.62 ms | 480 |
| 32 | Baseline | 2,095,892 | 2,962,754 | 2,877,204 | 564 ms | 187–199 ms | 3.56 ms | 1,271 |
| 32 | Compact | 2,096,788 | 2,924,254 | 2,869,964 | 500 ms | 159–165 ms | 2.77 ms | 1,056 |

At 32 decisions the same adaptive allocator spends the freed lookup budget on
floor keys and direct tables to reduce scheduled exchanges. Total key bytes
rise by 896; encoded records shrink by 38,500 bytes per holder. Full body
admission, record framing, and READY prefix expansion are accounted separately
in the output. The local run stages records directly and retires both READY
inventories; it measures no transport or online latency.

## Exactness and binding

- **Indexed reciprocal.** Each row uses the original certified integers, zero
  padding, origin, cyclic domain `D`, and fresh independent shift `r`. For padded
  row `v`, let `Δt = v[t] - v[t-1]`. At any opened `y`, the result is
  `v[D-1] - Σ Δt · 1[((y-r) mod D) < t]` in the output ring. This telescopes to the
  original table on **every** cyclic index, including endpoints, wraparound, and
  padding. The interval key uses the existing evaluator; select it only when
  its packed bytes beat the dense share. Compact and dense representations have
  distinct fingerprints. Public differences are recomputed from bound public
  rows rather than transferred as holder material.
- **Fused score.** The first layer commits the initial prompt at column zero.
  Inductively, every other K and every later Q at that layer comes from one of
  the two public embeddings, with the same exact row-local normalization and
  projection. Certify all four Q/K pairs for each head before issuance. If
  they yield the same exponential after both signed floors, those active lanes
  get that public constant; the prompt column retains one fresh full-interval
  key per query and head. Keep the whole first step and all later-layer scores
  on the original path. If the four pair outputs differ for any head, keep the
  original score path. Causal padding remains zero on both holders. The compact
  operation ID binds the original slot identity, its full score contract, and
  the public constants.
- Dealer packets retain separate masks and keys per holder. The existing
  session/graph/schedule checks and one-use inventory cover both encodings.
  Interval keys keep the established seed and correction widths and the combined
  score/indexed evaluator remains subject to the existing HMAC work limit.

## Reproduce

With checkout Python and the installed native score wheel:

```sh
PYTHONPATH=python uv run --no-sync python -c '
import pathlib, pllm, runpy
root = pathlib.Path("target/native-score-installed/pllm").resolve()
pllm.__path__.insert(0, str(root))
import pllm._native
assert pathlib.Path(pllm._native.__file__).parent == root
pllm.__path__.pop(0)
runpy.run_module("examples.benchmarks.client_light_lookup_compact", run_name="__main__")
' --threads 4
```
