# Generated shared layer on paced TCP

```sh
PYTHONPATH=python uv run --no-sync python -m examples.benchmarks.client_light_shared_layer --rtt-ms 30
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
