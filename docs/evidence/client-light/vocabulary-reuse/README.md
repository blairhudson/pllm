# History-independent layer reuse for private vocabulary feedback

The generated two-layer `vocabulary_fixture` does not admit a layer-0 output
table at any of its 16 decision positions for 256, 512, or 1024 candidates.
The private prompt at position 0 takes the ordinary path. At each continued
position, two inputs in the audit domain end in candidate 0 and give different
exact layer-0 outputs. For example, at position 15 with 256 candidates:

| Prompt row | Previous candidate repeated 14 times | Current candidate | Exact layer-0 output |
| --- | ---: | ---: | --- |
| `[-80, -80, -80, -80]` | 2 | 0 | `[-19, -11, -53, -6]` |
| `[80, 80, 80, 80]` | 13 | 0 | `[-20, -12, -52, -7]` |

The certificate's domain includes every prompt within the signed input bound
and every older candidate independently. The counterexamples use that domain;
they do not require those histories to arise from greedy decoding.

## Partial coverage

The audit compiles exact public QKV for every candidate and encloses the
private prompt QKV. For each public candidate query and attention head, it
groups historical values by their integer score, enumerates possible total
scores, and applies the same exact reciprocal and signed floors as the layer.
It propagates the resulting bounds through the attention projection, residual,
RMSNorm, and MLP, then through layer 1's first RMSNorm and QKV projection.
A bound must be a singleton for every candidate before a single lane can use a
public selection table.

| Candidates | Positions with layer-0 counterexample | Certified layer-0 candidate lanes per continued position | Certified layer-1 QKV candidate lanes per continued position | Complete QKV lanes, every continued position | Local certificate time |
| ---: | --- | ---: | ---: | ---: | ---: |
| 256 | 0–15 | 0 / 1,024 | 1,510–1,513 / 2,048 | 0 / 8 | 0.66 s |
| 512 | 0–15 | 0 / 2,048 | 3,102–3,117 / 4,096 | 0 / 8 | 1.37 s |
| 1024 | 0–15 | 0 / 4,096 | 5,737–6,139 / 8,192 | 0 / 8 | 2.82 s |

A non-singleton interval is inconclusive for that QKV lane. The independently
replayed counterexamples establish that the whole layer-0 table cannot work
under this contract. The audit only uses public parameters and synthetic
oracle inputs. It emits no runtime table for these fixtures and changes no
graph, KV append, preparation, or admission path. Timings are local certificate
construction only; the larger public rosters are not evidence of private
session admission or WAN performance.

## Reproduce

```sh
PYTHONPATH=python .venv/bin/python -m examples.benchmarks.client_light_vocabulary_reuse \
  > target/client-light-vocabulary-reuse.json
PYTHONPATH=python .venv/bin/python -m pytest -q tests/test_shared_vocabulary_reuse.py \
  tests/test_shared_qkv_projection.py tests/test_shared_layer_probe.py tests/test_shared_kv_probe.py
```

The [local results](local.json) include per-position, per-lane coverage and both exact witness
outputs. The test run passed 18 tests, including bounds checked against every
small-roster history for a grid of prompt values, and exact residual and QKV
tables for a positive-control layer whose output is independent of history.
