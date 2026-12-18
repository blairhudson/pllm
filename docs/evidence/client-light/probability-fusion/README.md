# Exact indexed-vector attention probabilities

Enable `SharedKVAttentionPlan(probability_method="indexed_vector", ...)` on a
layer with `score_method="fusion"`, `reciprocal_method="indexed"`, and reused
private prefix rows. The default remains `probability_method="floor"`. Public
feedback-score grouping is a separate method and cannot be combined on the same
layer. Both interval and packed-point score fusion support the selector output.

The score alphabet on the second layer has seven levels. Sum the secret-shared
exponentials to get the original denominator with its original causal mask.
For each admitted denominator, compute `P[i] = floor(alphabet[i] * inverse / S)`
using exactly the existing integer reciprocal. The denominator lookup returns
shares of `P[0]` and the consecutive differences `P[i] - P[i-1]`. One batch
of shared products gates the differences with the score's shared threshold
indicators. This recovers each individually floored probability before value
multiplication, including zero on causal padding. Both lookups open only
freshly masked indices; the selection uses existing one-use shared
multiplication. The admission schedule includes the vector table, score
selectors, selection triples, and all associated exchanges.

## Width 4, 48 decisions

The interval-score control and fused arm use the same integrated graph
fixture with adaptive global admission and four native threads. Simulated WAN:
30 ms RTT, enforced per-party 100 Mbps down / 40 Mbps up, peer and dealer links.
Two measured responses and idle refills per arm; times are per-response means.
See [ordinary benchmark output](rtt30.json).

| Metric | Probability floor | Indexed vector |
| --- | ---: | ---: |
| Second-layer probability floors | 3,600 | 0 |
| Full-graph opening/floor elements | 16,141 | 12,541 |
| Full-graph dependent duplexes | 1,630 | 1,402 |
| Peak duplexes in a step | 69 | 59 |
| Admitted key/table bytes per party | 2,097,132 | 2,096,865 |
| Admitted material body bytes per party | 3,168,023 | 3,460,193 |
| Peer TCP stream bytes per response, both directions | 1,860,934 | 2,297,898 |
| Pre-stocked wall seconds | 28.38 | 25.96 |
| Full cycle seconds including idle refill | 30.14 | 27.84 |
| Full-cycle tokens/s | 1.59 | 1.72 |

Directly removing the second-layer floor saves 48 duplexes. The adaptive
allocator spends the released key headroom on faster floors elsewhere; the
table shows the resulting full-graph schedule. The selector batch uses 21,312
triples and one duplex per step. Its increased traffic and material are charged
before admission. Both arms passed the independent token and committed-KV
oracle, consumed their stock once per cycle, and matched the admission quote
for initial and replacement stock. Full-cycle throughput rose 8.3%; peer
traffic rose 23.5%.

## Reproduce

```sh
env PYTHONPATH=target/native-score-installed uv run --no-sync python -c \
  'import pllm._native, runpy; pllm.__path__.insert(0,"python/pllm"); runpy.run_path("examples/benchmarks/client_light_probability_fusion.py",run_name="__main__")' --cycles 2
```

Pass `--quote-only` for estimates without execution. The focused test run
passed 70 cases. Regressions in
`tests/test_shared_probability_fusion.py` cover all denominators in sampled
certified rows, vector material binding and retirement, hidden score thresholds,
causal padding and the full 48-decision schedule.
