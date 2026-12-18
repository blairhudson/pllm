# Generated shared layer on paced TCP

```sh
PYTHONPATH=python uv run --no-sync python -m examples.benchmarks.client_light_shared_layer --rtt-ms 30
PYTHONPATH=python uv run --no-sync python -m examples.benchmarks.client_light_shared_layer --compare-rounds --rtt-ms 30
PYTHONPATH=python uv run --no-sync python -m pytest -q tests/test_shared_layer_probe.py tests/test_wan_exchange.py
```

[One matched run](rtt30.json), with 100 Mbps down and 40 Mbps up shared
per party and 15 ms propagation per direction. Each arm uses a fresh session
and one persistent duplex connection. Three supplied rows are followed by
one new row. Replay recomputes the whole four-row prefix on the second step.
Times below exclude the separate handshake (666 bytes total, 16–17 ms).

| Arm | Prefill online (s) | Decode online (s) | Decode local preparation (s) | Decode exchanges | Decode TCP bytes each way | Decode fresh bytes per party |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Replay, serial gate/up, Beaver | 5.879 | 5.935 | 0.006 | 347 | 160,101 | 146,368 |
| Resident KV | 5.940 | 5.942 | 0.008 | 347 | 107,023 | 36,592 |
| + batched gate/up | 5.900 | 5.874 | 0.008 | 343 | 106,052 | 36,592 |
| + hybrid exact floors | 2.342 | 2.338 | 1.151 | 136 | 35,223 | 28,682 |

Resident KV removes 75% of decode material but no waits. Batching projections
saves four exchanges. Hybrid floors reduce online decode time by 60.2% versus
batched Beaver while adding 1.14 s of local preparation. Prefill preparation
also rises from 0.017 to 3.212 s. Both steps' material is issued before
connecting. Fresh bytes count mask and triple arrays and encoded keys, not
expanded keys, delivery, framing or process memory.

The hybrid schedule spends 80 exchanges on attention, 21 on each RMSNorm,
10 on the MLP and two each on QKV and output projections. Five 16-bit
attention floors use eight serial upper carry products each. The other
shifts use short FSS comparisons. At 15 ms per simultaneous exchange the
**propagation floor is 2.04 s** for one layer, including 1.20 s for attention
alone. Even removing all attention waits leaves 0.84 s. A faster dealer alone
cannot reach one token/s across multiple layers.

## Reducing dependent exchanges

[Matched follow-up](rounds-rtt30.json) at the same 30 ms RTT and enforced
100/40 Mbps per party. All arms use resident KV, batched gate/up and
[tree expansion of comparison keys](../dpf-expansion/README.md). The first
row remeasures the previous hybrid schedule with that faster preparation.
Each subsequent row adds one change. Times exclude the handshake.

| Cumulative arm | Prefill exchanges | Decode exchanges | Decode online (s) | Decode local prep (s) | Decode TCP bytes each way | Decode fresh bytes/party |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hybrid | 136 | 136 | 2.344 | 0.216 | 35,223 | 28,682 |
| + reduced attention | 132 | 130 | 2.217 | 0.213 | 33,745 | 26,862 |
| + tree carries | 112 | 110 | 1.890 | 0.214 | 28,441 | 27,150 |
| + staircase RMSNorm | 90 | 88 | 1.498 | 0.281 | 24,136 | 32,959 |

- Attention combines consecutive half-square floors and uses the public
  initial reciprocal directly. Savings depend on the causal positions.
- Each 16-bit floor reduces its eight upper borrow steps in four batches
  (4, 3, 1, 1 products per lane). Five such floors save 20 exchanges at
  the cost of 12 extra decode triples per party. Fewer frame headers more
  than offset the extra openings at this width.
- Each RMSNorm drops from 21 to 10 exchanges by comparing against all
  change points of the same integer Newton result in parallel. This costs
  extra comparison keys. The method requires a public sum bound at most
  1,023 and at most 16,384 comparison elements.

All arms matched every output and KV word. Online decode fell 36.1% while
fresh bytes rose 14.9%. Attention still takes 54 of 88 exchanges; the
two norms take 20 and the MLP and projections take 14. Propagation alone
costs **1.32 s** per decode row at this RTT.

## Exact reciprocal lookup

[Matched 30 ms RTT run](lookup-rtt30.json), 100 Mbps down / 40 Mbps up per
party, four native offline expansion workers. After the
[native install](../native-prep/README.md#reproduce), run from the checkout:

```sh
PYTHONPATH=target/native-prep-installed uv run --no-sync python -c 'import pllm,pllm._native,runpy; pllm.__path__.insert(0,"python/pllm"); runpy.run_path("examples/benchmarks/client_light_shared_layer.py",run_name="__main__")' --compare-lookup --native-threads 4 --rtt-ms 30
```

| Resident decode | Prefill / decode exchanges | Decode lookup comparisons | TCP bytes each way | Fresh bytes/party | Local prep (s) | Online (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reduced Newton | 90 / 88 | 0 | 24,136 | 32,959 | 0.050 | 1.468 |
| Lookup | 54 / 54 | 384 | 16,806 | 99,251 | 0.117 | 0.953 |
| Lookup + tight bound | 54 / 54 | 40 | 13,903 | 30,316 | 0.037 | 0.889 |

Lookup evaluates change points of the same four-step integer reciprocal
in one comparison batch. It replaces 36 decode exchanges with two. The
original bound nearly tripled material. Taking the largest absolute refined
inverse across the public RMSNorm sum domain and rounding magnitudes up at
both signed floors tightens the normalized input bound from 256 to 80.
This narrows the denominator interval without inspecting any secret input.
All prefill and decode outputs and KV words matched the integer reference.
The [convergence control](../convergence/README.md) found no removable
Newton steps at the original fixture bounds.

## Scope and checks

`SharedLayerPlan` combines two Newton RMSNorms, quantized public projections,
causal polynomial attention (two query heads, one KV head, head width two),
both residuals and a six-wide quadratic gated MLP. The generated hidden width
is four, Q8 with RMSNorm epsilon 1 and Q16 attention probabilities. The
normalization, activation and attention **approximations** are fixed across
arms. Exactness refers to their signed integer floors. Batching stacks rows
with equal shifts; no floor moves through a dot product.

The harness checks every output row and cached key/value against independent
integer arithmetic. The last attention projection differs from uniform
attention, and both residual branches contribute. It checks actual frames,
opened elements, inventory consumption and directional pacer counters. A
regression injects an MLP failure after KV append and verifies session abort,
cache retirement and burn of unused material.

Two party-local runtimes run in one process with test peer fingerprints,
a trusted local dealer and harness-only reconstruction. Only peer TCP is
shaped. These are supplied hidden rows, without positional transforms,
token selection, feedback, client or dealer transport. This is neither trained
inference throughput nor a matched comparison with FuseFSS's ring, table
normalization, validity checks or full-width geometry.
